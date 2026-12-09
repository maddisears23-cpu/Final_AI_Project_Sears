"""Deterministic scheduling tools over a single day's local planning window."""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations

MIN_RECOVERY_MINUTES = 30
RECOVERY_ID = "recovery"
MEAL_CATEGORIES = ("Breakfast", "Lunch", "Dinner")
MEAL_TIME_REQUIRED = "You need to make time to eat all 3 meals: breakfast, lunch, and dinner."


@dataclass(frozen=True)
class FlexibleActivity:
    id: str
    title: str
    category: str
    minutes: int
    required: bool
    earliest: str | None = None
    latest: str | None = None
    cost_cents: int = 0


def timestamp(value):
    if not isinstance(value, str):
        raise ValueError("Use timestamps in YYYY-MM-DDTHH:MM format.")
    try:
        result = datetime.strptime(value, "%Y-%m-%dT%H:%M")
    except ValueError:
        raise ValueError("Use valid dates and times in YYYY-MM-DDTHH:MM format.") from None
    if stamp(result) != value:
        raise ValueError("Use timestamps in YYYY-MM-DDTHH:MM format.")
    return result


def stamp(value):
    return value.isoformat(timespec="minutes")


def plan_rows(value):
    if not isinstance(value, list):
        raise ValueError("Provide an array of proposed blocks.")
    for row in value:
        if not isinstance(row, dict) or set(row) != {"id", "start", "end"}:
            raise ValueError("Each block needs an id, start, and end.")
        if not all(isinstance(field, str) for field in row.values()):
            raise ValueError("Block IDs and timestamps must be text.")
        if not row["id"].strip():
            raise ValueError("Each block needs a nonempty activity ID.")
        if timestamp(row["end"]) <= timestamp(row["start"]):
            raise ValueError(f'{row["id"]} must end after it starts.')
    return value


class Scheduler:
    """Owns trusted inputs. The model supplies only IDs and proposed times."""

    def __init__(self, start, end, commitments, assignments, social, budget_cents, preferences,
                 commitment_labels=None, *, flexible=(), fixed_costs=None,
                 suggest_social=True, recovery_minutes=MIN_RECOVERY_MINUTES, meal_count=None):
        self.start, self.end = timestamp(start), timestamp(end)
        if self.end <= self.start:
            raise ValueError("Bedtime must be after wake-up on the selected day.")
        # Negative costs could turn a budget check into a credit. Reject them at the data boundary.
        if type(budget_cents) is not int or budget_cents < 0:
            raise ValueError("The daily budget must be a nonnegative amount.")
        self.commitments = [row.copy() for row in plan_rows(commitments)]
        self.commitment_labels = commitment_labels or {}
        ids = {row["id"] for row in self.commitments}
        if RECOVERY_ID in ids or len(ids) != len(self.commitments):
            raise ValueError("Mandatory commitments must have unique activity IDs.")
        for rows in (assignments, social):
            if not isinstance(rows, list):
                raise ValueError("Assignment and social inputs must be lists.")
            for row in rows:
                item = row.get("id") if isinstance(row, dict) else None
                if not isinstance(item, str) or not item.strip() or item in ids or item == RECOVERY_ID:
                    raise ValueError("Assignments and social activities must have unique activity IDs.")
                ids.add(item)
                if type(row.get("minutes")) is not int or not 1 <= row["minutes"] <= 1440:
                    raise ValueError(f"{item} must have a duration between 1 and 1440 whole minutes.")
        for row in assignments:
            timestamp(row.get("deadline"))
        for row in social:
            if type(row.get("cost_cents")) is not int or row["cost_cents"] < 0:
                raise ValueError(f'{row["id"]} must have a nonnegative cost.')
            if "start" not in row:
                raise ValueError("Social activities need a start time or a flexible start.")
            if row["start"] is not None:
                timestamp(row["start"])
            if (not isinstance(row.get("title", row["id"]), str) or type(row.get("friend_plan")) is not bool
                    or not isinstance(row.get("tags"), list)
                    or not all(isinstance(tag, str) for tag in row["tags"])):
                raise ValueError("Social activities must have a title, friend-plan flag, and list of tags.")
        self.assignments = {row["id"]: row for row in assignments}
        self.social = {row["id"]: row for row in social}
        self.flexible = {}
        for activity in flexible:
            if (not isinstance(activity, FlexibleActivity) or not activity.id.strip()
                    or activity.id in ids or activity.id == RECOVERY_ID
                    or type(activity.minutes) is not int or not 1 <= activity.minutes <= 1440
                    or type(activity.required) is not bool
                    or type(activity.cost_cents) is not int or activity.cost_cents < 0):
                raise ValueError("Invalid flexible activity ID, duration, requirement, or cost.")
            if activity.earliest is not None:
                timestamp(activity.earliest)
            if activity.latest is not None:
                timestamp(activity.latest)
            if activity.earliest and activity.latest and activity.earliest >= activity.latest:
                raise ValueError(f"{activity.title} needs a valid scheduling window.")
            self.flexible[activity.id] = activity
            ids.add(activity.id)
        self.fixed_costs = dict(fixed_costs or {})
        if any(item not in {row["id"] for row in self.commitments}
               or type(cost) is not int or cost < 0 for item, cost in self.fixed_costs.items()):
            raise ValueError("Invalid cost for a fixed activity.")
        self.budget_cents = budget_cents
        self.preferences = {tag.strip().casefold() for tag in preferences if tag.strip()}
        self.suggest_social = suggest_social
        if type(recovery_minutes) is not int or not MIN_RECOVERY_MINUTES <= recovery_minutes <= 1440:
            raise ValueError("Invalid required recovery duration.")
        self.recovery_minutes = recovery_minutes
        if meal_count is not None and (type(meal_count) is not int or not 0 <= meal_count <= len(MEAL_CATEGORIES)):
            raise ValueError("Main meal count must be a whole number from 0 to 3.")
        self.meal_count = meal_count

    def fixed_recovery_minutes(self):
        return sum((timestamp(row["end"]) - timestamp(row["start"])) // timedelta(minutes=1)
                   for row in self.commitments
                   if self.commitment_labels.get(row["id"], ("", ""))[1] == "Recovery")

    def labels(self):
        return (dict(self.commitment_labels)
                | {key: (row["title"], "Academics") for key, row in self.assignments.items() if "title" in row}
                | {key: (row.get("title", key), "Social") for key, row in self.social.items()}
                | {key: (row.title, row.category) for key, row in self.flexible.items()}
                | {RECOVERY_ID: ("Recovery", "Recovery")})

    def get_schedule(self):
        commitments = []
        for row in self.commitments:
            title, category = self.commitment_labels.get(row["id"], (row["id"], "Commitment"))
            commitments.append({**row, "title": title, "category": category})
        return {"wake_up": stamp(self.start), "bedtime": stamp(self.end),
                "mandatory_commitments": commitments}

    def find_free_time(self, blocks):
        occupied = sorted(self.commitments + plan_rows(blocks), key=lambda row: row["start"])
        cursor = self.start
        free = []
        for row in occupied:
            left = min(timestamp(row["start"]), self.end)
            if left > cursor:
                free.append({"start": stamp(cursor), "end": stamp(left),
                             "minutes": (left - cursor) // timedelta(minutes=1)})
            cursor = max(cursor, timestamp(row["end"]))
        if cursor < self.end:
            free.append({"start": stamp(cursor), "end": stamp(self.end),
                         "minutes": (self.end - cursor) // timedelta(minutes=1)})
        return {"free_blocks": free}

    def check_conflicts(self, blocks):
        conflicts = []
        for first, second in combinations(self.commitments + plan_rows(blocks), 2):
            # Half-open intervals reject double-booking and permit back-to-back blocks.
            if first["start"] < second["end"] and second["start"] < first["end"]:
                conflicts.append({"first": first, "second": second})
        return {"conflicts": conflicts}

    def prioritize_assignments(self):
        def priority(row):
            due = timestamp(row["deadline"])
            return due - timedelta(minutes=row["minutes"]), due, row["id"]

        return {"assignments": sorted(self.assignments.values(), key=priority),
                "ranking": "Earliest latest-start time first (deadline minus estimated work time)."}

    def matching_social(self):
        friends = [row for row in self.social.values() if row["friend_plan"]]
        if not self.suggest_social:
            return friends
        samples = [row for row in self.social.values() if not row["friend_plan"]]
        if self.preferences:
            samples = [row for row in samples if self.preferences.intersection(row["tags"])]
        else:
            # A small fallback gives planners options without dumping the catalog.
            samples = samples[:2]
        return friends + samples

    def find_social_activities(self):
        return {"activities": self.matching_social()}

    def allowed_activity_ids(self):
        """Return exact, case-sensitive IDs allowed in the flexible schedule."""
        return (RECOVERY_ID, *self.assignments, *self.flexible, *(row["id"] for row in self.matching_social()))

    def require_flexible_ids(self, blocks):
        offered = set(self.allowed_activity_ids())
        fixed = {row["id"] for row in self.commitments}
        for row in blocks:
            if row["id"] in fixed:
                raise ValueError(f'{row["id"]} is fixed and cannot be moved or duplicated.')
            if row["id"] not in offered:
                raise ValueError(f'{row["id"]} is not an available flexible activity.')

    def check_budget(self, blocks):
        costs = {key: row["cost_cents"] for key, row in self.social.items()}
        costs.update({key: row.cost_cents for key, row in self.flexible.items()})
        total = sum(self.fixed_costs.values()) + sum(costs.get(row["id"], 0) for row in plan_rows(blocks))
        return {"total_cents": total, "budget_cents": self.budget_cents,
                "remaining_cents": self.budget_cents - total, "within_budget": total <= self.budget_cents}

    def window_issues(self, rows):
        return [f'{row["id"]} falls outside waking hours.' for row in rows
                if not self.start <= timestamp(row["start"]) < timestamp(row["end"]) <= self.end]

    def feasibility_issues(self):
        """Find impossible days using only required inputs, before calling Groq."""
        issues = self.window_issues(self.commitments)
        for overlap in self.check_conflicts([])["conflicts"]:
            issues.append(f'Fixed commitments {overlap["first"]["id"]} and {overlap["second"]["id"]} overlap.')
        if issues:
            return issues

        required_flexible = [activity for activity in self.flexible.values() if activity.required]
        minimum_cost = sum(self.fixed_costs.values()) + sum(row.cost_cents for row in required_flexible)
        if minimum_cost > self.budget_cents:
            issues.append(f"Required activities cost ${minimum_cost / 100:.2f}, exceeding the "
                          f"${self.budget_cents / 100:.2f} daily budget.")
        # Homework can be split and all work is available at wake-up. For every deadline,
        # cumulative required minutes must fit into the real free intervals before it.
        free = self.find_free_time([])["free_blocks"]
        missing_meal_time = False
        for activity in required_flexible:
            earliest = timestamp(activity.earliest) if activity.earliest else self.start
            latest = timestamp(activity.latest) if activity.latest else self.end
            if not any(min(timestamp(gap["end"]), latest) - max(timestamp(gap["start"]), earliest)
                       >= timedelta(minutes=activity.minutes) for gap in free):
                issues.append(f"{activity.id} needs a continuous {activity.minutes}-minute opening in its time window.")
                missing_meal_time |= activity.category in MEAL_CATEGORIES
        required = 0
        for row in sorted(self.assignments.values(), key=lambda item: item["deadline"]):
            required += row["minutes"]
            deadline = timestamp(row["deadline"])
            available = sum(max(0, (min(timestamp(gap["end"]), deadline) - timestamp(gap["start"]))
                                // timedelta(minutes=1)) for gap in free)
            if required > available:
                issues.append(f'{row["id"]} cannot be completed on time with the other required work. '
                              f'By {row["deadline"]}, {required} homework minutes are due, '
                              f'but only {available} minutes are free.')
        total_free = sum(gap["minutes"] for gap in free)
        activity_minutes = sum(row.minutes for row in required_flexible)
        scheduled_recovery = self.fixed_recovery_minutes() + sum(
            row.minutes for row in required_flexible if row.category == "Recovery")
        recovery_needed = max(0, self.recovery_minutes - scheduled_recovery)
        if required + activity_minutes + recovery_needed > total_free:
            if not issues:
                issues.append(f'{total_free} free minutes cannot fit {required} homework minutes, '
                              f'{activity_minutes} requested activity minutes, and '
                              f'{recovery_needed} remaining recovery minutes.')
            missing_meal_time |= any(row.category in MEAL_CATEGORIES for row in required_flexible)
        if self.meal_count == len(MEAL_CATEGORIES) and missing_meal_time:
            issues.append(MEAL_TIME_REQUIRED)
        return issues

    def validate_schedule(self, blocks):
        """Validate the displayed timeline, including fixed commitments supplied by the app."""
        try:
            blocks = plan_rows(blocks)
        except ValueError as error:
            return {"valid": False, "issues": [str(error)]}

        issues = self.window_issues(self.commitments + blocks)
        conflicts = self.check_conflicts(blocks)["conflicts"]
        for conflict in conflicts:
            issues.append(f'{conflict["first"]["id"]} overlaps {conflict["second"]["id"]}.')

        work = dict.fromkeys(self.assignments, 0)
        recovery = self.fixed_recovery_minutes()
        scheduled_once = set()
        allowed_ids = self.allowed_activity_ids()
        offered = set(allowed_ids)
        invalid_id = False
        fixed_ids = {row["id"] for row in self.commitments}
        for row in blocks:
            item = row["id"]
            start, end = timestamp(row["start"]), timestamp(row["end"])
            minutes = (end - start) // timedelta(minutes=1)
            if item in self.assignments:
                work[item] += minutes
                if end > timestamp(self.assignments[item]["deadline"]):
                    issues.append(f"{item} ends after its deadline.")
            elif item == RECOVERY_ID:
                recovery += minutes
            elif item in self.flexible:
                activity = self.flexible[item]
                if item in scheduled_once:
                    issues.append(f"{item} must be scheduled once as a continuous block.")
                scheduled_once.add(item)
                if minutes != activity.minutes:
                    issues.append(f"{item} requires exactly {activity.minutes} minutes.")
                if activity.earliest and row["start"] < activity.earliest:
                    issues.append(f"{item} must start at or after {activity.earliest}.")
                if activity.latest and row["end"] > activity.latest:
                    issues.append(f"{item} must end by {activity.latest}.")
                if activity.category == "Recovery":
                    recovery += minutes
            elif item in offered:
                activity = self.social[item]
                if item in scheduled_once:
                    issues.append(f"{item} is scheduled more than once.")
                scheduled_once.add(item)
                if minutes != activity["minutes"]:
                    issues.append(f'{item} requires {activity["minutes"]} minutes.')
                if activity["start"] and row["start"] != activity["start"]:
                    issues.append(f'{item} must start at {activity["start"]}.')
            else:
                invalid_id = True
                issues.append(f"{json.dumps(item)} is not an available flexible activity.")
                if item in fixed_ids:
                    issues.append(f"{item} is fixed and cannot be moved or duplicated.")

        if invalid_id:
            issues.append("Use only these exact activity IDs: " + ", ".join(map(json.dumps, allowed_ids)) + ".")
        for item, minutes in work.items():
            required = self.assignments[item]["minutes"]
            if minutes != required:
                issues.append(f"{item} needs exactly {required} work minutes. Scheduled {minutes}.")
        for activity in self.flexible.values():
            if activity.required and activity.id not in scheduled_once:
                issues.append(f"{activity.id} is required and must be scheduled for {activity.minutes} minutes.")
        if self.meal_count is not None:
            meals = [self.commitment_labels.get(row["id"], ("", ""))[1] for row in self.commitments]
            meals.extend(self.flexible[item].category for item in scheduled_once if item in self.flexible)
            meal_total = sum(category in MEAL_CATEGORIES for category in meals)
            if meal_total != self.meal_count:
                issues.append(f"Schedule exactly {self.meal_count} separate meals. Found {meal_total}.")
            if self.meal_count == len(MEAL_CATEGORIES) and (
                meal_total != self.meal_count or not set(MEAL_CATEGORIES).issubset(meals)
            ):
                issues.append(MEAL_TIME_REQUIRED)
        if recovery < self.recovery_minutes:
            issues.append(f'Schedule at least {self.recovery_minutes} minutes of recovery total using ID "{RECOVERY_ID}"'
                          f' for flexible recovery. '
                          f'Only {recovery} recovery minutes were scheduled.')
        budget = self.check_budget(blocks)
        if not budget["within_budget"]:
            issues.append("Social activities exceed the daily budget.")
        return {"valid": not issues, "issues": issues, "conflicts": conflicts,
                "recovery_minutes": recovery, **budget}
