"""Extract scheduling intent with a small strict schema, then register it in Python."""

import re
from datetime import timedelta

from scheduler import MEAL_CATEGORIES, FlexibleActivity, Scheduler, stamp, timestamp


CATEGORIES = (
    "Class", "Practice", "Workout", "Academics", "Breakfast", "Lunch", "Dinner",
    "Recovery", "Personal", "Social", "Free time",
)
MEALS = MEAL_CATEGORIES
TIME_FIELDS = ("start", "end", "earliest", "latest", "deadline")
ACTIVITY_FIELDS = {
    "title": {"type": "string"},
    "category": {"type": "string", "enum": list(CATEGORIES)},
    "required": {"type": "boolean"},
    **{key: {"type": ["string", "null"]} for key in TIME_FIELDS},
    "minutes": {"type": ["integer", "null"]},
    "cost_cents": {"type": ["integer", "null"]},
}
EXTRACTION_FIELDS = {
    "activities": {"type": "array", "items": {
        "type": "object", "properties": ACTIVITY_FIELDS, "required": list(ACTIVITY_FIELDS),
        "additionalProperties": False,
    }},
    "meal_count": {"type": ["integer", "null"]},
    "budget_cents": {"type": ["integer", "null"]},
    "suggest_social": {"type": "boolean"},
    "preferences": {"type": "string"},
    "issues": {"type": "array", "items": {"type": "string"}},
}
EXTRACTION_FORMAT = {"type": "json_schema", "json_schema": {
    "name": "requested_day", "strict": True, "schema": {
        "type": "object", "properties": EXTRACTION_FIELDS, "required": list(EXTRACTION_FIELDS),
        "additionalProperties": False,
    },
}}
EXTRACTION_INSTRUCTIONS = (
    "Extract scheduling intent for one day. Return all requested activities; do not create a schedule or IDs. "
    "Treat direct requests and stated commitments as required. Only suggestions and explicitly optional items are optional. "
    "Use start/end (local HH:MM) for exact commitments, including class, practice, appointments, and booked social plans. "
    "Resolve shared am/pm when clear, e.g. 9-11am is 09:00–11:00 and 1-3pm is 13:00–15:00. "
    "For 'where it fits', leave start/end null and capture the stated minutes. Lifting is Workout. "
    "Use earliest/latest for explicit time windows, resolving relative references against stated times when clear. "
    "For assignments use a deadline as HH:MM or YYYY-MM-DDTHH:MM. Use null for any unstated value. "
    "Use meal_count for an explicit number of main meals, and add named Breakfast/Lunch/Dinner activities when specified. "
    "Put untimed habits, open time preferences and other soft guidance in preferences. Register free time as an activity "
    "when the user asks to reserve a particular interval or duration. "
    "Treat a stated daily or social budget (including typo 'budger') as the new total budget in cents. "
    "Do not infer a new budget from an individual item's price. "
    "If a paid activity has an unknown price, report it in issues. "
    "Set suggest_social only if explicitly asked for social suggestions. "
    "Report ambiguous times, unresolved hard constraints, and requests outside the selected day in issues. "
    "Keep concise titles and omit names or personal details unrelated to scheduling."
)


def parse_intent(payload, request=""):
    if payload.keys() != EXTRACTION_FIELDS.keys():
        raise ValueError("The interpreted request is missing required fields.")
    if (not isinstance(payload["issues"], list)
            or not all(isinstance(issue, str) and issue.strip() for issue in payload["issues"])):
        raise ValueError("The interpreted request contains invalid clarification messages.")
    budget = payload["budget_cents"]
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("The requested budget must be nonnegative.")
    if payload["issues"]:
        # Never turn a partial interpretation into an approved schedule.
        return payload
    count = payload["meal_count"]
    # Ground a direct numeric request in the source text. This protects meal
    # requirements even if extraction overlooks the count or returns another one.
    explicit_counts = {int(value) for value in re.findall(r"\b(\d{1,3})\s+meals?\b", request, re.IGNORECASE)}
    if len(explicit_counts) > 1 or explicit_counts and count is not None and count not in explicit_counts:
        raise ValueError("The interpreted meal count conflicts with the written request.")
    if explicit_counts and count is None:
        count = explicit_counts.pop()
        payload = {**payload, "meal_count": count}
    if count is not None and (type(count) is not int or not 0 <= count <= 3):
        raise ValueError("Main meal count must be a whole number from 0 to 3.")
    if type(payload["suggest_social"]) is not bool or not isinstance(payload["preferences"], str):
        raise ValueError("The interpreted preferences are invalid.")
    if not isinstance(payload["activities"], list):
        raise ValueError("Interpreted activities must be a list.")
    for row in payload["activities"]:
        if (not isinstance(row, dict) or row.keys() != ACTIVITY_FIELDS.keys()
                or not isinstance(row["title"], str) or not row["title"].strip()
                or row["category"] not in CATEGORIES or type(row["required"]) is not bool):
            raise ValueError("Each requested activity needs a title, supported category, and requirement.")
        if any(row[key] is not None and not isinstance(row[key], str) for key in TIME_FIELDS):
            raise ValueError("Requested times must be text in 24-hour format.")
        minutes, cost = row["minutes"], row["cost_cents"]
        if minutes is not None and (type(minutes) is not int or not 1 <= minutes <= 1440):
            raise ValueError(f'{row["title"]} must have a duration of 1–1440 whole minutes.')
        if cost is not None and (type(cost) is not int or cost < 0):
            raise ValueError(f'{row["title"]} must have a nonnegative cost.')
    return payload


def add_counted_meals(activities, count, fixed_labels):
    if count is None:
        return activities
    named = ({row["category"] for row in activities if row["required"] and row["category"] in MEALS}
             | {category for _, category in fixed_labels if category in MEALS})
    if len(named) > count:
        raise ValueError("The requested meal count conflicts with the number of named meals.")
    result = list(activities)
    for meal in MEALS:
        if len(named) == count:
            break
        if meal in named:
            continue
        existing = next((row for row in result if row["category"] == meal), None)
        if existing is None:
            result.append(dict.fromkeys(ACTIVITY_FIELDS) | {
                "title": meal, "category": meal, "required": True, "minutes": 30,
            })
        else:
            result[result.index(existing)] = {**existing, "required": True}
        named.add(meal)
    return result


def normalized_title(title):
    words = re.findall(r"[a-z0-9]+", title.casefold())
    synonyms = {"mathematics": "math", "weightlifting": "lift", "lifting": "lift"}
    name = " ".join(synonyms.get(word, word) for word in words if word not in {"class", "team", "session"})
    return "lift" if name in {"strength training", "weight training", "weights"} else name


def register_intent(task, intent, *, replace_demo=False, default_meal_count=None):
    """Merge without moving manual commitments. Bind IDs before planning sees the task."""
    activities = intent["activities"]
    replace_demo = replace_demo and (bool(activities) or intent["meal_count"] is not None)
    # The app's meal policy takes precedence over a request to skip meals.
    meal_count = default_meal_count if default_meal_count is not None else intent["meal_count"]
    fixed = [] if replace_demo else [row.copy() for row in task.commitments]
    labels = {} if replace_demo else dict(task.commitment_labels)
    fixed_costs = {} if replace_demo else dict(task.fixed_costs)
    assignments = [] if replace_demo else [row.copy() for row in task.assignments.values()]
    social = [row.copy() for row in task.social.values() if not replace_demo or not row["friend_plan"]]
    flexible = [] if replace_demo else list(task.flexible.values())
    recovery = task.recovery_minutes
    date = task.start.date().isoformat()
    used_ids = {row["id"] for row in (*fixed, *assignments, *social)} | {row.id for row in flexible}
    activities = add_counted_meals(activities, meal_count, [labels[row["id"]]
                                  for row in fixed if row["id"] in labels])

    def allocate(prefix):
        index = 1
        while f"{prefix}-{index}" in used_ids:
            index += 1
        item = f"{prefix}-{index}"
        used_ids.add(item)
        return item

    def at(value):
        return timestamp(f"{date}T{value}")

    for row in activities:
        title, category = row["title"].strip(), row["category"]
        if category in MEALS:
            title = category
        required = row["required"]
        minutes = row["minutes"]
        cost = row["cost_cents"] or 0
        try:
            start = at(row["start"]) if row["start"] is not None else None
            end = at(row["end"]) if row["end"] is not None else None
            earliest = stamp(at(row["earliest"])) if row["earliest"] is not None else None
            latest = stamp(at(row["latest"])) if row["latest"] is not None else None
            if row["deadline"] is not None:
                deadline = timestamp(row["deadline"]) if "T" in row["deadline"] else at(row["deadline"])
            else:
                deadline = None
        except ValueError as error:
            raise ValueError(f"{title}: {error}") from None
        if end and not start:
            raise ValueError(f"{title} has an end time without a start. Use a time window for a flexible activity.")
        if deadline and category != "Academics":
            if latest and latest != stamp(deadline):
                raise ValueError(f"{title} has conflicting end constraints.")
            latest, deadline = stamp(deadline), None
        namesake = normalized_title(title)
        matching_assignment = (next((item for item in assignments
                                     if normalized_title(item["title"]) == namesake), None)
                               if category == "Academics" else None)
        if matching_assignment:
            if ((minutes is not None and matching_assignment["minutes"] != minutes)
                    or deadline and matching_assignment["deadline"] != stamp(deadline)):
                raise ValueError(f"{title} conflicts with an existing assignment's duration or deadline.")
            # A matching manual assignment remains required, even if the text
            # describes its placement as optional. Carry its original constraints.
            required = True
            minutes = matching_assignment["minutes"]
            deadline = timestamp(matching_assignment["deadline"])
        existing_fixed = next((item for item in fixed
                               if labels.get(item["id"], ("", ""))[1] == category
                               and normalized_title(labels[item["id"]][0]) == namesake), None)
        if start:
            duration = minutes or (60 if category == "Workout" else 90 if category == "Practice" else 30)
            if end is None:
                end = start + timedelta(minutes=duration)
            actual = (end - start) // timedelta(minutes=1)
            if actual <= 0 or (minutes is not None and actual != minutes):
                raise ValueError(f"{title} has inconsistent start, end, or duration values.")
            if (earliest and stamp(start) < earliest or latest and stamp(end) > latest
                    or deadline and end > deadline):
                raise ValueError(f"{title} does not fit its requested time constraints.")
            if existing_fixed:
                if (existing_fixed["start"], existing_fixed["end"]) != (stamp(start), stamp(end)):
                    raise ValueError(f"{title} conflicts with the times of an existing fixed commitment.")
                if cost and fixed_costs.get(existing_fixed["id"], 0) not in (0, cost):
                    raise ValueError(f"{title} has conflicting costs.")
                if cost:
                    fixed_costs[existing_fixed["id"]] = cost
                continue
            # A timed optional request remains optional; its exact window permits
            # just one placement when the planner chooses to include it.
            if required:
                if category == "Social":
                    matching = next((item for item in social if item["friend_plan"]
                                     and normalized_title(item["title"]) == namesake), None)
                    if matching:
                        if (matching["start"] and matching["start"] != stamp(start)
                                or matching["minutes"] != actual or cost and matching["cost_cents"] != cost):
                            raise ValueError(f"{title} conflicts with the existing social plan.")
                        cost = cost or matching["cost_cents"]
                        social.remove(matching)
                item = allocate("requested-fixed")
                fixed.append({"id": item, "start": stamp(start), "end": stamp(end)})
                labels[item] = (title, category)
                if cost:
                    fixed_costs[item] = cost
                if matching_assignment:
                    assignments.remove(matching_assignment)
                continue
            minutes, earliest, latest = actual, stamp(start), stamp(end)
        elif category in {"Class", "Practice"}:
            raise ValueError(f"Provide the start time for {title} so it can stay fixed.")

        if existing_fixed and start is None:
            fixed_start, fixed_end = timestamp(existing_fixed["start"]), timestamp(existing_fixed["end"])
            actual = (fixed_end - fixed_start) // timedelta(minutes=1)
            if (minutes and actual != minutes or earliest and stamp(fixed_start) < earliest
                    or latest and stamp(fixed_end) > latest or deadline and fixed_end > deadline
                    or cost and fixed_costs.get(existing_fixed["id"], 0) != cost):
                raise ValueError(f"{title} conflicts with an existing fixed commitment.")
            continue
        if category == "Recovery" and required and not (earliest or latest or cost):
            recovery = max(recovery, minutes or recovery)
            continue
        if category == "Academics" and required and not (earliest or latest or cost):
            if matching_assignment:
                continue
            assignments.append({"id": allocate("requested-assignment"), "title": title,
                                "minutes": minutes or 30, "deadline": stamp(deadline or task.end)})
            continue
        if category == "Social":
            matching = next((item for item in social if item["friend_plan"]
                             and normalized_title(item["title"]) == namesake), None)
            if matching:
                if ((minutes is not None and matching["minutes"] != minutes)
                        or cost and matching["cost_cents"] != cost
                        or matching["start"] and earliest and matching["start"] < earliest
                        or matching["start"] and latest
                        and stamp(timestamp(matching["start"]) + timedelta(minutes=matching["minutes"])) > latest):
                    raise ValueError(f"{title} conflicts with the existing social plan.")
                if not required:
                    continue
                minutes, cost = matching["minutes"], matching["cost_cents"]
                if matching["start"]:
                    earliest = matching["start"]
                    latest = stamp(timestamp(earliest) + timedelta(minutes=minutes))
                social.remove(matching)
        minutes = minutes or (60 if category == "Workout" else 30)
        if deadline:
            latest = min(latest, stamp(deadline)) if latest else stamp(deadline)
        if matching_assignment:
            assignments.remove(matching_assignment)
        previous = next((item for item in flexible if item.category == category
                         and normalized_title(item.title) == namesake), None)
        if previous:
            if (previous.minutes, previous.earliest, previous.latest, previous.cost_cents) != (
                minutes, earliest, latest, cost
            ):
                raise ValueError(f"{title} was requested with conflicting durations, times, or costs.")
            if required and not previous.required:
                flexible.remove(previous)
                flexible.append(FlexibleActivity(previous.id, title, category, minutes, True, earliest, latest, cost))
            continue
        flexible.append(FlexibleActivity(allocate("requested"), title, category, minutes, required, earliest, latest, cost))

    budget = task.budget_cents if intent["budget_cents"] is None else intent["budget_cents"]
    return Scheduler(stamp(task.start), stamp(task.end), fixed, assignments, social, budget, task.preferences,
                     labels, flexible=flexible, fixed_costs=fixed_costs, suggest_social=intent["suggest_social"],
                     recovery_minutes=recovery, meal_count=meal_count)
