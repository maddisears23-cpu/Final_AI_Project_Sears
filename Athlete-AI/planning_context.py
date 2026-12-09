"""Privacy projection and bounded working state for the two-stage planner."""

import re
from dataclasses import dataclass


OMITTED = (
    "API credentials and environment configuration",
    "User-entered commitment, assignment, and friend-plan titles",
    "Unmatched catalog entries and raw interest tags",
    "Raw assistant prose, reasoning, and the full activity log",
)


def scrub_preferences(text):
    """Remove common pasted credential and contact formats from an optional hint."""
    patterns = (
        r"\b(?:gsk_|sk-|sk_)[a-zA-Z0-9_\-]+",
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        r"(?<!\w)(?:\+?1[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)",
        r"(?i)\b(?:[A-Z_]*API_KEY|bearer)\s*(?:[:=]\s*)?\S+",
    )
    for pattern in patterns:
        text = re.sub(pattern, "[redacted]", text)
    return text.strip()


def summarize(name, result):
    """Project a local tool result down to the fields needed for planning."""
    if "error" in result:
        return {"error": result["error"]}
    if name == "get_schedule":
        return {"wake_up": result["wake_up"], "bedtime": result["bedtime"],
                "mandatory_commitments": [
                    {key: row[key] for key in ("id", "category", "start", "end")}
                    for row in result["mandatory_commitments"]
                ]}
    if name == "prioritize_assignments":
        return {"assignments": [{key: row[key] for key in ("id", "deadline", "minutes")}
                                for row in result["assignments"]]}
    if name == "find_social_activities":
        return {"activities": [
            {"id": row["id"], "minutes": row["minutes"], "cost_cents": row["cost_cents"],
             **({"start": row["start"], "kind": "friend plan"} if row["friend_plan"]
                else {"activity": row.get("title", row["id"])})}
            for row in result["activities"]
        ]}
    if name == "find_free_time":
        return {"free_blocks": [{key: row[key] for key in ("start", "end")}
                                for row in result["free_blocks"]]}
    if name == "validate_schedule":
        # Issues already identify the overlapping blocks. Keep precise times in the local log.
        return {key: result[key] for key in ("valid", "issues", "recovery_minutes", "total_cents", "budget_cents")
                if key in result}
    return result


@dataclass
class PlanningContext:
    """One retrieved snapshot plus the latest draft and Python feedback."""

    observation: dict | None = None
    proposal: dict | None = None
    feedback: dict | None = None
