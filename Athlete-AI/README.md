# AthleteLife AI

A Streamlit daily planner for college student-athletes. The preloaded example contains classes, practice, a workout, two assignments, dinner with a friend, a budget, and waking hours. All calendar and social activity data come from the form or the local JSON sample.

## Run locally

Use Python 3.11 or newer and a Groq API key. The app uses Groq's OpenAI-compatible endpoint at `https://api.groq.com/openai/v1` through the OpenAI Python SDK.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
nano .env
```

In the project-root `.env` file next to `app.py`, add `GROQ_API_KEY=your_groq_key_here`, replacing the placeholder with your actual key. When you click **Generate My Day**, the planner reads `.env` again. A nonblank key in that file takes precedence over an exported key. The default model is `openai/gpt-oss-120b`. Set `GROQ_MODEL` to use another Groq model that supports local tool calling. In Nano, save with Ctrl+O, press Enter, and exit with Ctrl+X. Git ignores `.env`.

```sh
python -m streamlit run app.py
```

Click **Generate My Day** in **AI Daily Planner** for the preloaded example. Open **Agent Activity** to inspect the Python calls and their returned data. To demonstrate a budget tradeoff, lower the example budget below the cost of dinner and generate another plan. The model chooses its calls and may submit a valid plan on its first attempt. To demonstrate a failed validation, try placing one of the fixed commitments over another.

## Explain the ReAct loop

In **AI Daily Planner**, describe a day in plain language or keep the box empty to plan from the manual tables. Nonblank text adds **one structured extraction request before planning**. Python registers the extracted activities with exact IDs, merges duplicate commitments, and rejects conflicting inputs. A new agenda replaces untouched demo rows for that run. Edited Schedule Input rows stay in place. The planning loop still uses at most four requests, so a text-based run uses at most five requests total.

Give exact times for fixed commitments and durations or time windows for flexible activities. The planner requires explicit requests by default and treats suggestions as optional. A numeric meal request reserves separate main meals, with a 30-minute default when no duration is given. The planner leaves unallocated time open and only offers catalog social suggestions when asked. Plans that omit required activities, meals, or recovery fail Python validation.

1. **Act** — Groq receives one tool, `get_planning_context`, with an empty argument schema. Python checks the actual tool call and executes the retrieval. Agent Activity records that call and the returned observation.
2. **Observe and draft** — A separate request sends the compact observation as data and uses Groq strict JSON Schema to generate a schedule. This request includes no tool definitions or tool messages. Both GPT-OSS 20B and 120B support this mode.
3. **Validate and revise** — Python parses the response and checks the complete schedule. A rejected draft can be revised using the latest Python feedback. Only a valid schedule is approved. Agent Activity distinguishes Python validation from the actual model tool call.

The daily window uses local wall-clock times with bedtime later than wake-up on the selected date. Fixed commitments are always included. Every entered assignment must receive its full estimated time by its deadline. The planner reserves at least 30 minutes for recovery, and social activities are optional. A timed friend plan keeps its specified start if included.

## Context management

- **Local task state.** `Scheduler` holds waking hours, fixed commitments, assignment deadlines and durations, flexible social options, social-interest tags, and the budget in cents. Streamlit stores it in a `PlanningSession` with the optional planner preference, current run, and any error. A fingerprint ties each run to its inputs. Editing those inputs clears the previous result. This state is scoped to the current Streamlit session.
- **Retrieval on demand.** The first request only asks for the no-argument context tool. Once Groq calls it, Python retrieves time ranges, anonymous activity IDs, required homework, budget, and eligible social options. Only matching social samples and explicit friend plans are returned. With no interests, the app offers up to two sample options.
- **Compact observations.** User-entered titles and raw interest tags stay local. The next request carries the compact tool result as JSON data. The API key authenticates the HTTP client only, and optional scheduling preferences pass through credential/contact redaction.
- **Bounded working context.** Each schedule request includes one retrieved snapshot and, on revision, the latest usable draft and Python feedback. Raw model prose, reasoning, and earlier drafts are excluded. After any optional extraction request, planning makes at most four requests, including context retrieval and up to three schedule attempts.

- **Inspect and reset.** In **Agent Activity → Context Management**, inspect the retrieved categories, retained observations, and omissions. **Reset planning session** in **AI Daily Planner** clears commitments, assignments, social plans, preferences, budget, and run history. It resets the date and waking-hour defaults. Use **Demo Mode → Load sample student-athlete schedule** to restore the sample.

## Safeguards and mock calendar

Before calling Groq, Python checks mandatory commitments and compares the work due by each deadline with the actual available minutes. This accounts for homework split across open blocks and also reserves 30 minutes for recovery. Infeasible inputs produce an explanation without moving fixed commitments.

Only the no-argument context tool is exposed to Groq. Python checks the call's name, ID, and arguments before dispatch and checks the shape and time ranges of the separate schedule JSON. The scheduler merges the original fixed commitments with each proposal and checks the full timeline for overlaps, waking hours, assignment times and deadlines, recovery, and the spending cap. Rejection details go back to the agent so it can revise within the four-request limit. Automatic SDK retries are disabled.

In **AI Daily Planner**, review the approved schedule and click **Confirm and save to mock calendar**. Python validates the same schedule again before saving a copy. Saving replaces any previous entry for that date. **Mock calendar** shows confirmed days for the current Streamlit session. Resetting the planning form leaves confirmed entries intact. No real calendar is connected.

## Tests

```sh
python -m pytest
```

The tests run the real Python tools and exercise the agent loop with a test client that supplies model tool selections. They run without credentials. Running the dashboard uses the live Groq API.
