"""Retrieve via a genuine Groq tool call, then draft with strict JSON output."""

import json
import re
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass, field

from openai import APIConnectionError, OpenAIError

from natural_language import EXTRACTION_FORMAT, EXTRACTION_INSTRUCTIONS, parse_intent, register_intent
from planning_context import PlanningContext, scrub_preferences, summarize
from scheduler import RECOVERY_ID, Scheduler, plan_rows, stamp


MAX_PLANNING_ITERATIONS = 4
CONTEXT_TOOL = "get_planning_context"
CONTEXT_PURPOSE = "Read fixed commitments, availability, homework, social options, preferences, and budget."
CONTEXT_TOOLS = [{"type": "function", "function": {
    "name": CONTEXT_TOOL,
    "description": "Retrieve the student's daily planning inputs.",
    "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
}}]
def schedule_format(allowed_ids):
    # Constrain decoding to the same IDs the Python validator accepts. Build a
    # fresh schema for each task so IDs cannot leak between users or runs.
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "daily_schedule",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"blocks": {"type": "array", "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "enum": list(allowed_ids)},
                        "start": {"type": "string"},
                        "end": {"type": "string"},
                    },
                    "required": ["id", "start", "end"],
                    "additionalProperties": False,
                }}},
                "required": ["blocks"],
                "additionalProperties": False,
            },
        },
    }


INSTRUCTIONS = (
    "Plan one student-athlete day. Return a JSON object with blocks. Include flexible blocks only: "
    "Copy IDs exactly from allowed_activity_ids. Use local YYYY-MM-DDTHH:MM times. "
    "Fixed commitments are included automatically. Fit every assignment's exact work minutes "
    "by its deadline. Work may be split. "
    "Include the mandatory recovery time using the exact ID in required_recovery. "
    "Include every required flexible activity as one block with its exact minutes and time window. "
    "Place breakfast, lunch, and dinner at sensible times of day in that order. "
    "Use one recovery block if possible, without padding the schedule. Leave unallocated time open. "
    "Stay within waking hours and budget, and avoid overlaps. Social options are optional unless required. "
    "Treat optional preferences as suggestions; keep every scheduling constraint. "
    "If provided with a previous draft and Python feedback, revise the draft to resolve the issues."
)


@dataclass
class PlanningRun:
    log: list = field(default_factory=list)
    context: PlanningContext = field(default_factory=PlanningContext)
    has_preferences: bool = False
    blocks: list | None = None
    validation: dict | None = None
    status: str = "No plan met the scheduling constraints."
    issues: list = field(default_factory=list)
    iterations: int = 0
    extraction_requests: int = 0
    task: Scheduler | None = None


def get_planning_context(scheduler, preferences):
    """Execute one read-only tool and project its result before it leaves Python."""
    return (
        summarize("get_schedule", scheduler.get_schedule())
        | summarize("find_free_time", scheduler.find_free_time([]))
        | summarize("prioritize_assignments", scheduler.prioritize_assignments())
        | summarize("find_social_activities", scheduler.find_social_activities())
        | {"budget_cents": scheduler.budget_cents, "preferences": preferences,
           "allowed_activity_ids": list(scheduler.allowed_activity_ids()),
           "required_recovery": {"id": RECOVERY_ID, "minimum_minutes": max(
               0, scheduler.recovery_minutes - scheduler.fixed_recovery_minutes()
               - sum(row.minutes for row in scheduler.flexible.values()
                     if row.required and row.category == "Recovery"))}}
        | ({"flexible_activities": [
            {key: value for key, value in {
                "id": row.id, "category": row.category, "minutes": row.minutes, "required": row.required,
                "earliest": row.earliest, "latest": row.latest, "cost_cents": row.cost_cents or None,
            }.items() if value is not None} for row in scheduler.flexible.values()
        ]} if scheduler.flexible else {})
        | ({"required_meal_count": scheduler.meal_count} if scheduler.meal_count is not None else {})
        | ({"fixed_spending_cents": sum(scheduler.fixed_costs.values())} if scheduler.fixed_costs else {})
    )


def parse_object(raw):
    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("JSON contains duplicate fields.")
        return fields

    if not isinstance(raw, str):
        raise ValueError("Groq returned no JSON text.")
    try:
        value = json.loads(raw, object_pairs_hook=unique_fields)
    except json.JSONDecodeError:
        raise ValueError("Groq returned malformed JSON.") from None
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object.")
    return value


def first_choice(response):
    choices = getattr(response, "choices", None)
    if not choices or getattr(choices[0], "message", None) is None:
        raise ValueError("Groq returned a completion without a message.")
    choice = choices[0]
    if getattr(choice, "finish_reason", None) == "length":
        raise ValueError("Groq reached the completion-token limit.")
    return choice


def require_context_call(response):
    calls = first_choice(response).message.tool_calls
    if not calls or len(calls) != 1:
        raise ValueError("Expected one get_planning_context tool call.")
    call = calls[0]
    if getattr(call, "type", None) != "function" or call.function.name != CONTEXT_TOOL:
        raise ValueError("That tool is not on the planning allowlist.")
    if not isinstance(call.id, str) or not call.id.strip():
        raise ValueError("Groq returned a tool call without a valid ID.")
    if parse_object(call.function.arguments):
        raise ValueError("get_planning_context requires an empty argument object.")
    return call.id


def parse_draft(response):
    message = first_choice(response).message
    if message.tool_calls:
        raise ValueError("The schedule stage must return JSON content.")
    payload = parse_object(message.content)
    if payload.keys() != {"blocks"}:
        raise ValueError("The schedule must contain only a blocks array.")
    return plan_rows(payload["blocks"])


def inspect_failed_generation(data):
    """Inspect provider output locally and report parser facts without echoing its contents."""
    if isinstance(data, Mapping):
        arguments = data.get("attempted_arguments", data.get("arguments"))
        if not isinstance(arguments, str):
            return "Groq supplied structured failed-generation metadata without argument text."
    elif isinstance(data, str):
        arguments = data.strip()
        wrapped = re.search(r"<function(?:=|\s)[^>]*>(.*?)</function>", arguments, re.DOTALL)
        if wrapped:
            arguments = wrapped.group(1).strip()
    else:
        return None
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as error:
        return (f"Groq's failed generation was not valid JSON at line {error.lineno}, "
                f"column {error.colno} ({error.msg}).")
    if isinstance(parsed, dict):
        nested = parsed.get("arguments")
        if isinstance(nested, str) and nested != arguments:
            return inspect_failed_generation({"arguments": nested})
        if not parsed:
            return "Groq's failed-generation field contained an empty JSON object."
        return "Groq's failed-generation field contained a JSON object with fields; the context tool expects {}."
    return "Groq's failed generation was JSON, but the context tool expects an object."


def provider_diagnostics(error, client):
    """Return selected provider fields only. Never expose raw responses or request headers."""
    status = getattr(error, "status_code", None)
    body = getattr(error, "body", None)
    details = body.get("error", body) if isinstance(body, Mapping) else {}
    if not isinstance(details, Mapping):
        details = {}
    headers = getattr(getattr(error, "response", None), "headers", {})
    secret = getattr(client, "api_key", None)

    def sanitize(value):
        if not isinstance(value, str):
            return ""
        if isinstance(secret, str) and secret:
            value = value.replace(secret, "[redacted]")
        return " ".join(scrub_preferences(value).split())[:320]

    issue = f"Groq HTTP {status}" if isinstance(status, int) else f"Groq {type(error).__name__}"
    for value in (details.get("code") or getattr(error, "code", None),
                  details.get("type") or getattr(error, "type", None)):
        field = sanitize(value)
        if re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", field) and field not in issue:
            issue += f" · {field}"
    failed = details.get("failed_generation")
    if failed is None and isinstance(body, Mapping):
        failed = body.get("failed_generation")
    message = details.get("message")
    failed_text = (failed.get("attempted_arguments", failed.get("arguments"))
                   if isinstance(failed, Mapping) else failed)
    if isinstance(failed_text, str) and failed_text and isinstance(message, str):
        message = message.replace(failed_text, "[generation omitted]")
    message = sanitize(message)
    if message:
        issue += f" · {message}"
    elif isinstance(error, APIConnectionError) and error.__cause__ is not None:
        issue += f" · transport error: {type(error.__cause__).__name__}"

    issues = [issue]
    request_id = sanitize(headers.get("x-request-id") or getattr(error, "request_id", None))
    if re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", request_id):
        issues.append(f"Request ID {request_id}")
    retry_after = headers.get("retry-after")
    if status == 429 and isinstance(retry_after, str) and re.fullmatch(r"\d{1,9}(?:\.\d{1,3})?", retry_after):
        issues.append(f"Retry after {retry_after} seconds")
    diagnostic = inspect_failed_generation(failed)
    if diagnostic:
        issues.append(diagnostic)
    return issues


def run_agent(client, model, scheduler, max_turns=MAX_PLANNING_ITERATIONS, *, preferences="", replace_demo=False,
              default_meal_count=None):
    run = PlanningRun(task=scheduler)

    limit = max(0, min(max_turns, MAX_PLANNING_ITERATIONS))
    if limit < 2:
        run.status = "Planning needs one retrieval request and one schedule request."
        return run
    preferences = scrub_preferences(preferences)
    run.has_preferences = bool(preferences)
    options = {}
    if model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
        options["extra_body"] = {"reasoning_effort": "low", "include_reasoning": False}

    stage = "input extraction"
    try:
        if preferences:
            # One structured extraction request, outside the four planning
            # requests. It never approves a plan and exposes no tools.
            run.extraction_requests += 1
            response = client.chat.completions.create(
                model=model, messages=[
                    {"role": "system", "content": EXTRACTION_INSTRUCTIONS},
                    {"role": "user", "content": json.dumps({
                        "planning_date": scheduler.start.date().isoformat(), "day_start": stamp(scheduler.start),
                        "day_end": stamp(scheduler.end), "request": preferences,
                    }, separators=(",", ":"))},
                ], response_format=EXTRACTION_FORMAT, max_completion_tokens=1800, **options,
            )
            try:
                message = first_choice(response).message
                if message.tool_calls:
                    raise ValueError("Input extraction must return JSON content.")
                intent = parse_intent(parse_object(message.content), preferences)
                if intent["budget_cents"] is not None:
                    # The dashboard can reflect a valid requested budget even
                    # when a different issue prevents the plan from being approved.
                    run.task = copy(scheduler)
                    run.task.budget_cents = intent["budget_cents"]
                if intent["issues"]:
                    run.status = "Clarify the scheduling request before planning."
                    run.issues = [scrub_preferences(issue) for issue in intent["issues"]]
                    return run
                scheduler = register_intent(scheduler, intent, replace_demo=replace_demo,
                                            default_meal_count=default_meal_count)
                run.task = scheduler
                preferences = scrub_preferences(intent["preferences"])
            except (AttributeError, TypeError, ValueError) as error:
                run.status = "The scheduling request could not be registered."
                run.issues = [str(error) if isinstance(error, ValueError) else "Groq returned invalid extracted inputs."]
                return run
        else:
            # Keep manually entered social plans, but don't recommend catalog items unsolicited.
            if default_meal_count is None:
                scheduler = copy(scheduler)
                scheduler.suggest_social = False
            else:
                scheduler = register_intent(scheduler, {
                    "activities": [], "meal_count": None, "budget_cents": None, "suggest_social": False,
                }, default_meal_count=default_meal_count)
            run.task = scheduler

        # Check the merged, authoritative inputs before asking Groq to place blocks.
        run.issues = scheduler.feasibility_issues()
        if run.issues:
            run.status = "The required activities cannot fit under the current constraints."
            return run

        stage = "context retrieval"
        # ReAct action: ask for one genuine, argument-free tool call. Do not
        # expose a schedule-producing function or request structured output here.
        run.iterations += 1
        response = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": "Call get_planning_context with {}."}],
            tools=CONTEXT_TOOLS, tool_choice="required", parallel_tool_calls=False,
            max_completion_tokens=384, **options,
        )
        try:
            call_id = require_context_call(response)
        except (AttributeError, TypeError, ValueError) as error:
            run.status = "The planning context tool was not executed."
            run.issues = [str(error) if isinstance(error, ValueError) else "Groq returned a malformed tool call."]
            return run

        # ReAct observation: execute only after checking the actual provider call.
        # Pass the compact result as data to the next request, without tool roles
        # or a tool schema. Store no raw provider transcript or private labels.
        observation = get_planning_context(scheduler, preferences)
        run.context.observation = observation
        run.log.append({"tool": CONTEXT_TOOL, "source": "llm_tool", "call_id": call_id,
                        "purpose": CONTEXT_PURPOSE, "result": observation})

        stage = "structured schedule generation"
        response_format = schedule_format(observation["allowed_activity_ids"])
        base = [{"role": "system", "content": INSTRUCTIONS},
                {"role": "user", "content": json.dumps(observation, separators=(",", ":"))}]
        for _ in range(limit - 1):
            # ReAct revision: retain only the latest usable proposal and its
            # Python feedback. No previous assistant messages are replayed.
            messages = base.copy()
            if run.context.feedback is not None:
                messages.append({"role": "user", "content": json.dumps({
                    "previous_blocks": run.context.proposal, "python_feedback": run.context.feedback,
                }, separators=(",", ":"))})
            run.iterations += 1
            response = client.chat.completions.create(
                model=model, messages=messages, response_format=response_format,
                max_completion_tokens=1200, **options,
            )
            try:
                blocks = parse_draft(response)
            except (AttributeError, TypeError, ValueError) as error:
                blocks = None
                result = {"valid": False, "issues": [
                    str(error) if isinstance(error, ValueError) else "Groq returned a malformed schedule response."
                ]}
            else:
                # Approval is solely a Python decision over the exact blocks.
                # The validator merges the original fixed commitments and checks
                # availability, budget, deadlines, recovery, and overlaps.
                result = scheduler.validate_schedule(blocks)
            if run.context.feedback is None:
                status = "First proposal"
            elif blocks is not None and blocks != run.context.proposal:
                status = "Revised"
            else:
                status = "Resubmitted"
            entry = {"tool": "validate_schedule", "source": "local_validation",
                     "purpose": "Check the schedule JSON and scheduling constraints in Python.",
                     "result": result, "status": status + (" · Accepted" if result["valid"] else " · Rejected")}
            if blocks is not None:
                entry["proposal"] = blocks
                run.context.proposal = blocks
            run.log.append(entry)
            if result["valid"]:
                run.blocks, run.validation = blocks, result
                run.status, run.issues = "Approved plan", []
                return run
            run.issues = result["issues"]
            run.context.feedback = summarize("validate_schedule", result)
    except OpenAIError as error:
        run.status = f"Groq stopped during {stage}."
        run.issues = provider_diagnostics(error, client)
        return run

    run.status = f"The agent reached its {limit}-request limit without an approved schedule."
    return run
