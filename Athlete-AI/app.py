"""Streamlit dashboard for AthleteLife AI."""

import json
import os
import re
from dataclasses import dataclass
from datetime import date, time
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from html import escape
from math import isfinite
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import dotenv_values
from openai import APIConnectionError, AuthenticationError, OpenAI, OpenAIError, RateLimitError

from agent import MAX_PLANNING_ITERATIONS, PlanningRun, run_agent
from mock_calendar import MockCalendar
from natural_language import ACTIVITY_FIELDS, register_intent
from planning_context import OMITTED
from scheduler import MEAL_CATEGORIES, RECOVERY_ID, Scheduler, timestamp

PROJECT_DIR = Path(__file__).resolve().parent
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_MEAL_COUNT = len(MEAL_CATEGORIES)
DEMO = json.loads((PROJECT_DIR / "data" / "demo.json").read_text(encoding="utf-8"))


@dataclass
class PlanningSession:
    """Streamlit keeps the validated task and its run together for this input snapshot."""

    fingerprint: str
    task: Scheduler | None
    preferences: str
    run: PlanningRun | None = None
    error: str | None = None


def cents(amount):
    return int((Decimal(str(amount)) * 100).to_integral_value(rounding=ROUND_HALF_UP))


def required_text(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Fill in the {key} field on every row.")
    return value.strip()


def number(row, key, *, minimum):
    value = row.get(key)
    if type(value) not in (int, float) or not isfinite(value) or value < minimum:
        raise ValueError(f"Enter {key.lower()} of at least {minimum} on every row.")
    return value


def duration(row):
    value = number(row, "Minutes", minimum=1)
    if value > 1440 or value != int(value):
        raise ValueError("Enter a duration in whole minutes, from 1 to 1440.")
    return int(value)


def make_scheduler(day, wake, bed, fixed_rows, assignment_rows, friend_rows, budget, interests):
    if day is None or wake is None or bed is None:
        raise ValueError("Choose a planning date, wake-up time, and bedtime.")
    budget = number({"Budget": budget}, "Budget", minimum=0)

    def at(value):
        result = f"{day.isoformat()}T{value}"
        timestamp(result)
        return result

    labels = {RECOVERY_ID: ("Recovery", "Recovery")}
    fixed = []
    for index, row in enumerate(fixed_rows, 1):
        item = f"fixed-{index}"
        labels[item] = (required_text(row, "Activity"), required_text(row, "Type"))
        fixed.append({"id": item, "start": at(required_text(row, "Start")),
                      "end": at(required_text(row, "End"))})

    assignments = []
    for index, row in enumerate(assignment_rows, 1):
        item = f"assignment-{index}"
        title = required_text(row, "Assignment")
        deadline = required_text(row, "Deadline")
        timestamp(deadline)
        labels[item] = (title, "Academics")
        assignments.append({"id": item, "title": title, "deadline": deadline,
                            "minutes": duration(row)})

    social = []
    for index, row in enumerate(friend_rows, 1):
        item = f"friend-{index}"
        title = required_text(row, "Plan")
        raw_start = row.get("Start")
        if raw_start is None or isinstance(raw_start, float) and not isfinite(raw_start):
            start = ""
        elif isinstance(raw_start, str):
            start = raw_start.strip()
        else:
            raise ValueError("Enter social start times as HH:MM or leave them blank.")
        social.append({"id": item, "title": title, "start": at(start) if start else None,
                       "minutes": duration(row),
                       "cost_cents": cents(number(row, "Cost", minimum=0)),
                       "tags": [], "friend_plan": True})
    for index, row in enumerate(DEMO["catalog"], 1):
        social.append({**row, "id": f"social-{index}", "start": None, "friend_plan": False})
    labels.update({row["id"]: (row["title"], "Social") for row in social})
    scheduler = Scheduler(at(wake.isoformat(timespec="minutes")), at(bed.isoformat(timespec="minutes")),
                          fixed, assignments, social, cents(budget), interests.split(","),
                          commitment_labels=labels)
    return scheduler, labels


def metric_cards(*items):
    cards = "".join(f'<div class="al-metric"><span>{escape(label)}</span>'
                    f'<strong>{escape(value)}</strong></div>' for label, value in items)
    st.markdown(f'<div class="al-grid">{cards}</div>', unsafe_allow_html=True)


def money(cents_value):
    return f"${cents_value / 100:,.2f}"


def clock_range(row):
    return f'{row["start"][11:]}–{row["end"][11:]}'


def show_timeline(rows, labels):
    colors = {"Class": "academic", "Academics": "academic", "Practice": "athletic",
              "Workout": "athletic", "Social": "social"}
    html_rows = []
    for row in sorted(rows, key=lambda block: block["start"]):
        title, category = labels[row["id"]]
        color = colors.get(category, "personal")
        html_rows.append(f'<div class="al-row al-{color}"><time>{clock_range(row)}</time>'
                         f'<strong>{escape(title)}</strong><span>{escape(category)}</span></div>')
    if html_rows:
        st.markdown('<div class="al-timeline">' + "".join(html_rows) + '</div>', unsafe_allow_html=True)
    else:
        st.caption("No commitments for the selected day.")


def show_dashboard(day, scheduler, labels, run):
    st.header("Dashboard")
    st.write(f'Welcome back! Here’s your overview for {day:%A, %B %d}.')
    blocks = run.blocks if run and run.blocks is not None else []
    free = scheduler.find_free_time(blocks)["free_blocks"]
    upcoming = sorted((row for row in scheduler.assignments.values()
                       if timestamp(row["deadline"]) >= scheduler.start),
                      key=lambda row: row["deadline"])
    remaining = scheduler.check_budget(blocks)["remaining_cents"]
    free_hours, free_minutes = divmod(sum(row["minutes"] for row in free), 60)
    metric_cards(("Today’s commitments", str(len(scheduler.commitments))),
                 ("Available free time", f"{free_hours}h {free_minutes:02d}m"),
                 ("Upcoming assignments", str(len(upcoming))),
                 ("Remaining social budget", money(remaining)))
    st.caption("Free time and budget reflect the approved plan." if run and run.blocks is not None
               else "Free time and remaining budget reflect fixed commitments until a plan is approved.")
    if scheduler.check_conflicts([])["conflicts"]:
        st.warning("Some fixed commitments overlap. Review them in Schedule Input.")
    st.subheader("Today’s commitments")
    show_timeline(scheduler.commitments, labels)
    with st.expander("Available time blocks"):
        if not free:
            st.caption("There are no open blocks during waking hours.")
        for row in free:
            st.write(f'{clock_range(row)} · {row["minutes"]} min')
    st.subheader("Upcoming assignments")
    if not upcoming:
        st.caption("No upcoming deadlines in your assignment list.")
    for row in upcoming:
        deadline = timestamp(row["deadline"]).strftime("%b %d at %H:%M")
        st.text(f'{row["title"]} · Due {deadline} · {row["minutes"]} min')


def show_issues(result, labels):
    for issue in result.get("issues", []):
        # Keep quoted IDs exact while making unquoted references readable.
        parts = re.split(r'("(?:[^"\\]|\\.)*")', issue)
        for index in range(0, len(parts), 2):
            for item in sorted(labels, key=len, reverse=True):
                parts[index] = parts[index].replace(item, labels[item][0])
        st.text("".join(parts))


def show_activity(run, labels):
    st.header("Agent Activity")
    if run is None:
        st.info("Generate a day to inspect the agent’s tool calls and safeguard checks.")
        return
    with st.expander("Context Management"):
        st.write("**Retrieved through tools**")
        if run.context.observation is not None:
            st.write("Waking hours, fixed commitments, open time, assignment deadlines and durations, "
                     "registered flexible activities, eligible social options, and budget.")
        else:
            st.caption("No tool returned scheduling data.")
        st.write("**Retained between turns**")
        st.write("One compact tool result. A revision receives only the latest usable draft and Python feedback.")
        if run.has_preferences:
            st.write(f"• Natural-language input interpretation · {run.extraction_requests} separate API request")
        st.write("**Kept out of model context**")
        for item in OMITTED:
            st.write(f"• {item}")
    if run.blocks is None:
        st.warning(f"Safeguard status · {run.status}")
        show_issues({"issues": run.issues}, labels)
    else:
        st.success("Safeguard status · The complete schedule passed Python validation.")
    revisions = sum(entry.get("status", "").startswith("Revised") for entry in run.log)
    overlaps = {
        tuple(sorted((part["id"], part["start"], part["end"]) for part in conflict.values()))
        for entry in run.log for conflict in entry["result"].get("conflicts", [])
    }
    metric_cards(("Planning iterations", f"{run.iterations}/{MAX_PLANNING_ITERATIONS}"),
                 ("Tool calls", str(sum(entry["source"] == "llm_tool" for entry in run.log))),
                 ("Overlaps detected", str(len(overlaps))),
                 ("Schedule revisions", str(revisions)))
    for index, entry in enumerate(run.log, 1):
        status = f' · {entry["status"]}' if "status" in entry else ""
        label = entry["tool"] if entry["source"] == "llm_tool" else "Python validation"
        with st.expander(f'{index}. {label}{status}', expanded="status" in entry):
            st.write(entry["purpose"])
            result = entry["result"]
            for field, noun in (("mandatory_commitments", "fixed commitments"),
                                ("free_blocks", "open blocks"), ("conflicts", "overlaps"),
                                ("assignments", "ranked assignments"), ("activities", "matching options")):
                if field in result:
                    st.write(f'{len(result[field])} {noun} returned.')
            for conflict in result.get("conflicts", []):
                first, second = conflict["first"], conflict["second"]
                first_title = labels.get(first["id"], (first["id"],))[0]
                second_title = labels.get(second["id"], (second["id"],))[0]
                st.text(f'{first_title} {clock_range(first)} overlaps {second_title} {clock_range(second)}.')
            if "total_cents" in result:
                st.write(f'{money(result["total_cents"])} proposed of {money(result["budget_cents"])} available.')
            other_issues = [issue for issue in result.get("issues", ()) if " overlaps " not in issue]
            show_issues({"issues": other_issues}, labels)
            st.caption("Tool result" if entry["source"] == "llm_tool" else "Validation result")
            st.json(result, expanded=1)
            if "proposal" in entry:
                st.caption("Submitted schedule blocks")
                st.json(entry["proposal"], expanded=False)


def edit_rows(defaults, fields, key, column_config, *, state_key, remove_label):
    rows, revision = st.session_state.get(state_key, (defaults, 0))
    key = f"{key}-{revision}"
    # Keep the column headers available even after the last row is removed.
    text_fields = {field: "string" for field in fields if field not in {"Minutes", "Cost"}}
    table = pd.DataFrame(rows, columns=fields).astype(text_fields)
    columns = {field: st.column_config.TextColumn() for field in fields if field not in column_config}
    edited = st.data_editor(table, num_rows="dynamic", hide_index=True, key=key,
                            column_config=columns | column_config)
    rows = edited.astype(object).where(edited.notna(), None).to_dict("records")
    if rows:
        options = [f'{index + 1}. {row[fields[0]] or "Untitled row"}' for index, row in enumerate(rows)]
        selection = st.selectbox(remove_label, options, index=None, key=f"{key}-remove")
        if st.button("Delete selected row", disabled=selection is None, key=f"{key}-delete"):
            del rows[options.index(selection)]
            # Rebase the editor on the current rows so other pending edits are retained.
            st.session_state[state_key] = (rows, revision + 1)
            st.rerun()
    return rows


def read_inputs():
    generation = st.session_state.get("demo_generation", 0)
    blank = st.session_state.get("blank_planning_session", True)
    st.header("Schedule Input")
    st.caption("Add rows in each table. Use the 24-hour clock for times.")
    day = st.date_input("Planning date", None if blank else date.fromisoformat(DEMO["date"]),
                        key=f"day-{generation}")
    morning, evening = st.columns(2)
    wake = morning.time_input("Wake-up", None if blank else time.fromisoformat(DEMO["wake"]),
                              step=300, key=f"wake-{generation}")
    bed = evening.time_input("Bedtime", None if blank else time.fromisoformat(DEMO["bed"]),
                             step=300, key=f"bed-{generation}")
    st.caption("Blank date and time fields use today, 07:00 wake-up, and 22:30 bedtime.")
    st.subheader("Classes, practices, and workouts")
    fixed = edit_rows([] if blank else DEMO["commitments"], ("Activity", "Type", "Start", "End"),
                      f"fixed-{generation}", {"Type": st.column_config.SelectboxColumn(
                          options=["Class", "Practice", "Workout", "Other"])},
                      state_key="commitment_editor", remove_label="Commitment to remove")
    st.subheader("Assignments and deadlines")
    st.caption("Enter deadlines as YYYY-MM-DDTHH:MM. Include the work you want to finish on this day.")
    minutes = st.column_config.NumberColumn(min_value=1, max_value=1440, step=1, format="%d")
    assignments = edit_rows([] if blank else DEMO["assignments"], ("Assignment", "Deadline", "Minutes"),
                            f"assignments-{generation}", {"Minutes": minutes},
                            state_key="assignment_editor", remove_label="Assignment to remove")
    st.subheader("Social plans and budget")
    st.caption("Leave the start time blank for flexible plans.")
    friends = edit_rows([] if blank else DEMO["friends"], ("Plan", "Start", "Minutes", "Cost"),
                        f"friends-{generation}", {"Minutes": minutes, "Cost": st.column_config.NumberColumn(
                            min_value=0.0, step=0.01, format="dollar")},
                        state_key="social_editor", remove_label="Social plan to remove")
    interests = st.text_input("Social interests (comma-separated)", "" if blank else DEMO["preferences"],
                              key=f"interests-{generation}")
    budget = st.number_input("Daily spending budget ($)", min_value=0.0,
                             value=None if blank else float(DEMO["budget"]),
                             step=0.5, key=f"budget-{generation}", help="An empty budget uses $0.")
    return (day or date.today(), wake or time(7), bed or time(22, 30), fixed, assignments, friends,
            0.0 if budget is None else budget, interests)


def generate(scheduler, preferences, *, replace_demo=False):
    # Explain impossible days locally even when a Groq key is unavailable.
    issues = [] if preferences.strip() else scheduler.feasibility_issues()
    if issues:
        return PlanningRun(status="The required activities cannot fit under the current constraints.", issues=issues), None
    # Streamlit reruns in a long-lived process. Read the project file afresh
    # so an old or blank exported value cannot mask the saved key.
    try:
        local_config = dotenv_values(PROJECT_DIR / ".env", interpolate=False)
    except (OSError, UnicodeError):
        return None, "Could not read the .env file next to app.py. Check that it is readable and saved as UTF-8."
    api_key = (local_config.get("GROQ_API_KEY") or "").strip() or os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None, "Set GROQ_API_KEY in the .env file next to app.py to run the planner."
    model = (os.getenv("GROQ_MODEL", "").strip() or (local_config.get("GROQ_MODEL") or "").strip()
             or DEFAULT_GROQ_MODEL)
    try:
        with st.spinner("Planning your day and checking constraints…"):
            # Each request counts towards the hard cap. Disable hidden SDK retries.
            with OpenAI(base_url=GROQ_BASE_URL, api_key=api_key, timeout=45.0, max_retries=0) as client:
                # Strip the configured key even if pasted in a format the generic scrubber misses.
                return run_agent(client, model, scheduler, preferences=preferences.replace(api_key, "[redacted]"),
                                 replace_demo=replace_demo, default_meal_count=DEFAULT_MEAL_COUNT), None
    except AuthenticationError:
        return None, "Groq rejected the credentials. Check GROQ_API_KEY in .env."
    except RateLimitError:
        return None, "Groq's rate limit was reached. Wait a moment and try again."
    except APIConnectionError:
        return None, "Could not reach Groq. Check your connection and try again."
    except OpenAIError:
        # Provider error bodies can contain request data.
        return None, "Groq could not complete the request. Try again or check that GROQ_MODEL supports tool calling."


def has_untouched_demo_rows(inputs):
    return inputs[3:6] == (DEMO["commitments"], DEMO["assignments"], DEMO["friends"])


def show_planner(inputs, scheduler, labels, input_error):
    st.header("AI Daily Planner")
    preferences = st.text_area("Describe your day or add preferences", max_chars=1500,
                               placeholder="Try: Math class 9–11am, team practice 1–3pm, lift for an hour, and 3 meals.",
                               help="Include fixed times, requested activities, and preferences. A new agenda replaces "
                                    "untouched demo rows; edited Schedule Input rows are kept and checked for conflicts. "
                                    "Leave out credentials and contact details.",
                               key=f'planning-preferences-{st.session_state.get("demo_generation", 0)}')
    fingerprint = sha256(json.dumps([inputs, preferences], default=str, sort_keys=True).encode()).hexdigest()
    session = st.session_state.get("planning_session")
    if session is None or session.fingerprint != fingerprint:
        session = PlanningSession(fingerprint, scheduler, preferences)
        st.session_state["planning_session"] = session
    if st.button("Generate My Day", type="primary", disabled=scheduler is None):
        session.run, session.error = generate(session.task, session.preferences,
                                              replace_demo=has_untouched_demo_rows(inputs))
    st.button("Reset planning session", on_click=reset_planning_session,
              help="Clear this session’s commitments, assignments, preferences, budget, and agent activity.")

    if input_error:
        st.warning(input_error)
        return None
    if session.run is None and session.error is None:
        st.info("Generate a plan for the current inputs to see your color-coded timeline.")
        return None
    run, error = session.run, session.error
    if error:
        st.error(error)
        return None
    if run.task is not None:
        scheduler, labels = run.task, labels | run.task.labels()
    if run.blocks is not None:
        # Treat the view as another boundary: never show an old approval if the
        # exact blocks no longer pass validation for the current task.
        run.validation = scheduler.validate_schedule(run.blocks)
        if not run.validation["valid"]:
            run.blocks = None
            run.status = "The schedule failed the final safeguard check."
            run.issues = run.validation["issues"]
    if run.blocks is None:
        st.warning(run.status)
        show_issues({"issues": run.issues}, labels)
        st.caption("Open Agent Activity to see the checks that ran.")
    else:
        st.success(run.status)
        metric_cards(("Assignment work", f'{sum(row["minutes"] for row in scheduler.assignments.values())} min'),
                     ("Recovery", f'{run.validation["recovery_minutes"]} min'),
                     ("Social spending", money(run.validation["total_cents"])))
        st.subheader("Daily schedule")
        show_timeline(scheduler.commitments + run.blocks, labels)
        st.caption("Saving replaces any previous mock entry for this date. The mock calendar is stored in this browser session.")
        confirmed = st.button("Confirm and save to mock calendar")
        if confirmed:
            calendar = st.session_state.setdefault("mock_calendar", MockCalendar())
            try:
                saved_day = calendar.save(scheduler, run.blocks, labels, confirmed=confirmed)
            except ValueError as save_error:
                st.error(str(save_error))
            else:
                st.success(f"Saved {saved_day} to your mock calendar.")
    return run


def show_mock_calendar():
    calendar = st.session_state.get("mock_calendar")
    with st.expander("Mock calendar"):
        if calendar is None or not calendar.days:
            st.caption("No schedules have been confirmed and saved.")
            return
        for day, rows in sorted(calendar.days.items()):
            st.markdown(f"**{day}**")
            labels = {row["id"]: (row["title"], row["category"]) for row in rows}
            show_timeline(rows, labels)


def reset_planning_session():
    generation = st.session_state.get("demo_generation", 0)
    widget_keys = {f"{field}-{generation}" for field in (
        "day", "wake", "bed", "interests", "budget", "planning-preferences"
    )}
    editor_prefixes = tuple(f"{field}-{generation}-" for field in ("fixed", "assignments", "friends"))
    for key in list(st.session_state):
        if key in widget_keys or key.startswith(editor_prefixes):
            del st.session_state[key]
    st.session_state["demo_generation"] = generation + 1
    st.session_state.pop("planning_session", None)
    st.session_state.pop("commitment_editor", None)
    st.session_state.pop("assignment_editor", None)
    st.session_state.pop("social_editor", None)
    st.session_state.pop("demo_loaded", None)
    st.session_state["blank_planning_session"] = True


def load_demo_inputs():
    reset_planning_session()
    st.session_state["blank_planning_session"] = False
    st.session_state["demo_loaded"] = True


def demo_example(scenario):
    day = date.fromisoformat(DEMO["date"])
    budget = 8 if scenario == "Budget violation" else DEMO["budget"]
    scheduler, labels = make_scheduler(day, time.fromisoformat(DEMO["wake"]), time.fromisoformat(DEMO["bed"]),
                                       DEMO["commitments"], DEMO["assignments"], DEMO["friends"],
                                       budget, DEMO["preferences"])
    # In the demo, dinner with a friend covers dinner and still counts toward spending.
    dinner = DEMO["friends"][0]
    scheduler = register_intent(scheduler, {
        "activities": [dict.fromkeys(ACTIVITY_FIELDS) | {
            "title": dinner["Plan"], "category": "Dinner", "required": True, "start": dinner["Start"],
            "minutes": dinner["Minutes"], "cost_cents": cents(dinner["Cost"]),
        }],
        "meal_count": DEFAULT_MEAL_COUNT, "budget_cents": None, "suggest_social": False,
    })
    labels = labels | scheduler.labels()
    recovery = ("17:00", "17:30") if scenario == "Scheduling conflict" else ("17:45", "18:15")
    sample = [("assignment-1", "12:45", "14:00"), ("assignment-2", "14:00", "14:45"),
              (RECOVERY_ID, *recovery), ("requested-1", "08:00", "08:30"), ("requested-2", "12:15", "12:45")]
    blocks = [{"id": item, "start": f"{day}T{start}", "end": f"{day}T{end}"} for item, start, end in sample]
    return scheduler, labels, blocks, scheduler.validate_schedule(blocks)


def show_demo():
    st.header("Demo Mode")
    st.button("Load sample student-athlete schedule", on_click=load_demo_inputs)
    if st.session_state.pop("demo_loaded", False):
        st.success("Sample loaded. Open Schedule Input to edit it or AI Daily Planner to run Groq.")
    st.subheader("Safeguard examples")
    st.caption("These sample proposals run through the same Python validator as AI plans. "
               "Live Groq tool calls appear in Agent Activity.")
    scenario = st.radio("Example", ["Successful plan", "Scheduling conflict", "Budget violation"], horizontal=True)
    scheduler, labels, blocks, result = demo_example(scenario)
    if result["valid"]:
        st.success("Sample accepted · All scheduling safeguards passed.")
        show_timeline(scheduler.commitments + blocks, labels)
    else:
        st.error("Sample rejected · This proposal cannot become an approved schedule.")
        show_issues(result, labels)
        if not result["within_budget"]:
            st.write(f'{money(result["total_cents"])} proposed against a {money(result["budget_cents"])} budget.')


def main():
    st.set_page_config(page_title="AthleteLife AI", page_icon="🏟️", layout="wide")
    css = (PROJECT_DIR / "assets" / "dashboard.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.markdown('<div class="al-banner"><h1>AthleteLife AI</h1>'
                '<p>Plan your day around class, training, recovery, and friends.</p></div>',
                unsafe_allow_html=True)
    dashboard, schedule_input, planner, activity, demo = st.tabs(
        ["Dashboard", "Schedule Input", "AI Daily Planner", "Agent Activity", "Demo Mode"])
    with schedule_input:
        inputs = read_inputs()
    scheduler, labels, input_error = None, {}, None
    try:
        scheduler, labels = make_scheduler(*inputs)
    except ValueError as error:
        input_error = str(error)
        with schedule_input:
            st.warning(input_error)

    with planner:
        run = show_planner(inputs, scheduler, labels, input_error)
        show_mock_calendar()
    if run is not None and run.task is not None:
        scheduler, labels = run.task, labels | run.task.labels()
    with dashboard:
        if scheduler is None:
            st.header("Dashboard")
            st.warning("Complete the highlighted fields in Schedule Input to update your dashboard.")
        else:
            show_dashboard(inputs[0], scheduler, labels, run)
    with activity:
        show_activity(run, labels)
    with demo:
        show_demo()


if __name__ == "__main__":
    main()
