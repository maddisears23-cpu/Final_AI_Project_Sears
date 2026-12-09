import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from agent import run_agent
from mock_calendar import MockCalendar
from natural_language import ACTIVITY_FIELDS
from scheduler import Scheduler


def block(item, start, end):
    return {"id": item, "start": f"2026-12-07T{start}", "end": f"2026-12-07T{end}"}


def scheduler():
    return Scheduler(
        "2026-12-07T07:00", "2026-12-07T22:30", [block("practice", "09:00", "10:00")],
        [{"id": "math", "deadline": "2026-12-07T12:00", "minutes": 60},
         {"id": "history", "deadline": "2026-12-07T12:20", "minutes": 90}],
        [{"id": "dinner", "start": "2026-12-07T18:00", "minutes": 60,
          "cost_cents": 1200, "tags": [], "friend_plan": True},
         {"id": "movie", "start": None, "minutes": 90,
          "cost_cents": 800, "tags": ["film"], "friend_plan": False}],
        1000, ["outdoors"],
    )


def candidate():
    return [block("history", "07:30", "09:00"), block("math", "10:00", "11:00"),
            block("recovery", "11:00", "11:30")]


def tool_reply(name="get_planning_context", arguments=None, call_id="context"):
    call = SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(
        name=name, arguments=json.dumps({} if arguments is None else arguments)))
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))])


def schedule_reply(blocks):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        tool_calls=None, content=json.dumps({"blocks": blocks})))])


def extracted(activities=(), **overrides):
    result = {"activities": [dict.fromkeys(ACTIVITY_FIELDS) | {"required": True} | row for row in activities],
              "meal_count": None, "budget_cents": None, "suggest_social": False, "preferences": "", "issues": []}
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        tool_calls=None, content=json.dumps(result | overrides)))])


class PlannerTests(TestCase):
    def test_tools_use_fixed_commitments_and_preferences(self):
        tools = scheduler()
        self.assertEqual(tools.get_schedule()["mandatory_commitments"][0]["id"], "practice")
        self.assertEqual(tools.find_free_time([])["free_blocks"][0]["minutes"], 120)
        self.assertEqual(tools.prioritize_assignments()["assignments"][0]["id"], "history")
        self.assertEqual([row["id"] for row in tools.find_social_activities()["activities"]], ["dinner"])
        self.assertEqual(tools.check_conflicts(candidate())["conflicts"], [])

    def test_validation_checks_budget_deadlines_overlap_hours_and_recovery(self):
        tools = scheduler()
        self.assertTrue(tools.validate_schedule(candidate())["valid"])
        bad = [block("math", "11:30", "12:30"), block("history", "08:30", "09:00"),
               block("dinner", "21:55", "23:00"), block("practice", "09:00", "10:00")]
        issues = tools.validate_schedule(bad)["issues"]
        for expected in ("after its deadline", "overlaps", "outside waking hours",
                         "must start", "recovery", "exceed", "needs exactly",
                         "not an available flexible activity"):
            self.assertTrue(any(expected in issue for issue in issues), issues)

    def test_model_selected_tool_returns_data_and_structured_schedule_revises(self):
        client = Mock()
        client.chat.completions.create.side_effect = [tool_reply(), schedule_reply([]), schedule_reply(candidate())]
        tools = scheduler()
        with patch.object(tools, "get_schedule", wraps=tools.get_schedule) as retrieve:
            run = run_agent(client, "openai/gpt-oss-20b", tools)
        retrieve.assert_called_once_with()
        self.assertEqual(run.blocks, candidate())
        self.assertEqual([entry["source"] for entry in run.log],
                         ["llm_tool", "local_validation", "local_validation"])
        first, draft, revision = [call.kwargs for call in client.chat.completions.create.call_args_list]
        self.assertEqual(first["tools"][0]["function"]["name"], "get_planning_context")
        self.assertNotIn("response_format", first)
        for request in (draft, revision):
            self.assertNotIn("tools", request)
            self.assertNotIn("tool_choice", request)
            self.assertTrue(request["response_format"]["json_schema"]["strict"])
            self.assertEqual(request["extra_body"]["reasoning_effort"], "low")
        self.assertFalse(json.loads(revision["messages"][-1]["content"])["python_feedback"]["valid"])
        self.assertEqual(run.log[0]["call_id"], "context")
        self.assertEqual(run.log[-1]["status"], "Revised · Accepted")

    def test_preflight_reports_infeasible_homework_without_a_model_request(self):
        tools = scheduler()
        tools.assignments["math"]["deadline"] = "2026-12-07T07:30"
        client = Mock()
        run = run_agent(client, "test-model", tools)
        client.chat.completions.create.assert_not_called()
        self.assertIsNone(run.blocks)
        self.assertIn("only 30 minutes are free", run.issues[0])

    def test_safeguard_blocks_invalid_arguments_and_unlisted_tools(self):
        for name, arguments, issue in (("save", {}, "allowlist"),
                                       ("get_planning_context", {"unexpected": True}, "empty argument")):
            with self.subTest(name=name):
                tools = scheduler()
                client = Mock()
                client.chat.completions.create.return_value = tool_reply(name, arguments)
                with patch.object(tools, "get_schedule", wraps=tools.get_schedule) as retrieve:
                    run = run_agent(client, "test-model", tools)
                retrieve.assert_not_called()
                self.assertIsNone(run.blocks)
                self.assertIn(issue, run.issues[0])
                self.assertEqual(run.log, [])

    def test_invalid_model_responses_never_exceed_request_limit(self):
        client = Mock()
        client.chat.completions.create.side_effect = [tool_reply(), *[SimpleNamespace(choices=[])] * 3]
        run = run_agent(client, "test-model", scheduler(), max_turns=50)
        self.assertEqual(client.chat.completions.create.call_count, 4)
        self.assertEqual(run.iterations, 4)
        self.assertIsNone(run.blocks)
        self.assertIn("4-request", run.status)

    def test_mock_calendar_requires_confirmation_and_preserves_original_commitments(self):
        calendar = MockCalendar()
        tools = scheduler()
        blocks = candidate()
        labels = {item: (item, "Sample") for item in ("practice", "history", "math", "recovery")}
        with self.assertRaisesRegex(ValueError, "Confirm"):
            calendar.save(tools, blocks, labels, confirmed=False)
        with self.assertRaisesRegex(ValueError, "validation"):
            calendar.save(tools, [], labels, confirmed=True)
        self.assertEqual(calendar.days, {})
        day = calendar.save(tools, blocks, labels, confirmed=True)
        saved = calendar.days[day]
        self.assertIn({**tools.commitments[0], "title": "practice", "category": "Sample"}, saved)
        blocks[0]["start"] = "2026-12-07T08:00"
        self.assertEqual(saved[0]["start"], "2026-12-07T07:30")

    def test_scheduler_rejects_negative_budget(self):
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            Scheduler("2026-12-07T07:00", "2026-12-07T22:30", [], [], [], -1, [])

    def test_rejected_plan_is_never_published(self):
        client = Mock()
        client.chat.completions.create.side_effect = [tool_reply(), schedule_reply([])]
        run = run_agent(client, "test-model", scheduler(), max_turns=2)
        self.assertIsNone(run.blocks)
        self.assertEqual(run.log[-1]["status"], "First proposal · Rejected")

    def test_recovery_id_and_required_minutes_are_enforced_across_revisions(self):
        tools = scheduler()
        wrong_id = candidate()[:-1] + [block("Recovery-1", "11:00", "11:30")]
        too_short = candidate()[:-1] + [block("recovery", "11:00", "11:29")]
        client = Mock()
        client.chat.completions.create.side_effect = [
            tool_reply(), schedule_reply(wrong_id), schedule_reply(too_short), schedule_reply(candidate()),
        ]

        run = run_agent(client, "openai/gpt-oss-20b", tools)

        self.assertEqual(run.iterations, 4)
        self.assertEqual(run.blocks, candidate())
        self.assertEqual(run.validation["recovery_minutes"], 30)
        requests = [call.kwargs for call in client.chat.completions.create.call_args_list]
        self.assertNotIn("response_format", requests[0])
        observation = json.loads(requests[1]["messages"][1]["content"])
        expected_ids = ["recovery", "math", "history", "dinner"]
        self.assertEqual(observation["allowed_activity_ids"], expected_ids)
        self.assertEqual(observation["required_recovery"], {"id": "recovery", "minimum_minutes": 30})
        for request in requests[1:]:
            schema = request["response_format"]["json_schema"]["schema"]
            self.assertEqual(schema["properties"]["blocks"]["items"]["properties"]["id"]["enum"], expected_ids)
            self.assertNotIn("tools", request)
        wrong_feedback = json.loads(requests[2]["messages"][-1]["content"])["python_feedback"]
        self.assertFalse(wrong_feedback["valid"])
        self.assertEqual(wrong_feedback["recovery_minutes"], 0)
        self.assertIn('"Recovery-1" is not an available flexible activity.', wrong_feedback["issues"])
        self.assertTrue(any('using ID "recovery"' in issue for issue in wrong_feedback["issues"]))
        short_feedback = json.loads(requests[3]["messages"][-1]["content"])["python_feedback"]
        self.assertFalse(short_feedback["valid"])
        self.assertEqual(short_feedback["recovery_minutes"], 29)

    def test_context_keeps_only_compact_observation_and_latest_rejected_draft(self):
        tools = scheduler()
        tools.commitment_labels["practice"] = ("Private team name", "Practice")
        tools.assignments["math"]["title"] = "Private homework title"
        tools.social["dinner"]["title"] = "Private friend name"
        first_draft = [block("recovery", "10:30", "11:00")]
        client = Mock()
        client.chat.completions.create.side_effect = [
            extracted(preferences="Leave time to rest."), tool_reply(),
            schedule_reply(first_draft), schedule_reply([]), schedule_reply(candidate())
        ]
        run = run_agent(client, "test-model", tools, preferences="Leave time to rest. test@example.com gsk_fake123")
        messages = client.chat.completions.create.call_args.kwargs["messages"]
        self.assertEqual([message["role"] for message in messages], ["system", "user", "user"])
        observation = json.loads(messages[1]["content"])
        self.assertEqual(observation["mandatory_commitments"][0]["id"], "practice")
        self.assertEqual([row["id"] for row in observation["activities"]], ["dinner"])
        self.assertIn("Leave time to rest", observation["preferences"])
        feedback = json.loads(messages[2]["content"])
        self.assertEqual(feedback["previous_blocks"], [])
        self.assertFalse(feedback["python_feedback"]["valid"])
        for private in ("Private team name", "Private homework title", "Private friend name",
                        "test@example.com", "gsk_fake123"):
            for request in client.chat.completions.create.call_args_list:
                self.assertNotIn(private, json.dumps(request.kwargs["messages"]))
        self.assertEqual(run.blocks, candidate())

    def test_natural_language_class_practice_lift_and_three_meals(self):
        from app import DEMO, make_scheduler
        from datetime import date, time

        task, _ = make_scheduler(date.fromisoformat(DEMO["date"]), time.fromisoformat(DEMO["wake"]),
                                 time.fromisoformat(DEMO["bed"]), DEMO["commitments"], DEMO["assignments"],
                                 DEMO["friends"], DEMO["budget"], DEMO["preferences"])
        text = "I have class from 9-11am (math), team practice from 1-3pm, lift for an hour where it fits, and 3 meals."
        interpreted = extracted([
            {"title": "Math class", "category": "Class", "start": "09:00", "end": "11:00"},
            {"title": "Team practice", "category": "Practice", "start": "13:00", "end": "15:00"},
            {"title": "Lifting", "category": "Workout", "minutes": 60},
        ], meal_count=3)
        planned = [block("requested-1", "15:30", "16:30"), block("requested-2", "08:00", "08:30"),
                   block("requested-3", "11:30", "12:00"), block("requested-4", "18:30", "19:00"),
                   block("recovery", "16:30", "17:00")]
        client = Mock()
        client.chat.completions.create.side_effect = [
            interpreted, tool_reply(), schedule_reply(planned[:1] + planned[-1:]), schedule_reply(planned),
        ]

        run = run_agent(client, "openai/gpt-oss-20b", task, preferences=text, replace_demo=True)

        self.assertEqual(run.status, "Approved plan")
        self.assertEqual(run.extraction_requests, 1)
        self.assertEqual(run.iterations, 3)
        self.assertEqual(run.validation["conflicts"], [])
        self.assertGreaterEqual(run.validation["recovery_minutes"], 30)
        self.assertEqual(run.task.commitments, [
            block("requested-fixed-1", "09:00", "11:00"), block("requested-fixed-2", "13:00", "15:00"),
        ])
        self.assertEqual(run.task.labels()["requested-fixed-1"], ("Math class", "Class"))
        self.assertEqual(run.task.labels()["requested-fixed-2"], ("Team practice", "Practice"))
        self.assertEqual(run.task.flexible["requested-1"].minutes, 60)
        self.assertEqual(run.task.flexible["requested-1"].category, "Workout")
        self.assertEqual([run.task.flexible[row["id"]].category for row in run.blocks[1:4]],
                         ["Breakfast", "Lunch", "Dinner"])
        self.assertEqual(run.context.observation["activities"], [])
        self.assertIn("Schedule exactly 3 separate meals. Found 0.", run.log[1]["result"]["issues"])
        self.assertEqual(len(task.commitments), 4)
        requests = [call.kwargs for call in client.chat.completions.create.call_args_list]
        self.assertEqual(json.loads(requests[0]["messages"][1]["content"])["request"], text)
        self.assertNotIn("tools", requests[0])
        self.assertIn("tools", requests[1])
        self.assertNotIn("response_format", requests[1])
        planned_ids = requests[2]["response_format"]["json_schema"]["schema"]["properties"]["blocks"]["items"]
        self.assertEqual(set(planned_ids["properties"]["id"]["enum"]),
                         {"requested-1", "requested-2", "requested-3", "requested-4", "recovery"})

    def test_default_plans_require_three_meals_without_an_explicit_request(self):
        from app import DEFAULT_MEAL_COUNT

        recovery = [block("recovery", "14:00", "14:30")]
        meals = [block("requested-1", "08:00", "08:30"), block("requested-2", "12:00", "12:30"),
                 block("requested-3", "18:00", "18:30")]
        task = Scheduler("2026-12-07T07:00", "2026-12-07T22:30", [], [], [], 0, [])
        for text in ("", "Keep my evening quiet"):
            with self.subTest(text=text):
                client = Mock()
                responses = [tool_reply(), schedule_reply(recovery), schedule_reply(recovery + meals)]
                if text:
                    responses.insert(0, extracted(preferences=text))
                client.chat.completions.create.side_effect = responses
                run = run_agent(client, "test-model", task, preferences=text, default_meal_count=DEFAULT_MEAL_COUNT)
                self.assertEqual(run.blocks, recovery + meals)
                self.assertEqual(run.context.observation["required_meal_count"], 3)
                self.assertEqual([item.category for item in run.task.flexible.values()],
                                 ["Breakfast", "Lunch", "Dinner"])
                self.assertIn("Schedule exactly 3 separate meals. Found 0.", run.log[1]["result"]["issues"])

    def test_written_budget_replaces_manual_budget_even_when_meals_do_not_fit(self):
        from app import DEFAULT_MEAL_COUNT
        from scheduler import MEAL_TIME_REQUIRED

        task = Scheduler("2026-12-07T07:00", "2026-12-07T08:30", [], [], [], 1500, [])
        for budget in (900, 4000):
            with self.subTest(budget=budget):
                client = Mock()
                client.chat.completions.create.return_value = extracted(meal_count=2, budget_cents=budget)
                run = run_agent(client, "test-model", task, preferences=f"My budget is ${budget / 100:.2f}. Two meals.",
                                default_meal_count=DEFAULT_MEAL_COUNT)
                self.assertEqual(run.task.budget_cents, budget)
                self.assertEqual(run.task.meal_count, 3)
                self.assertEqual(task.budget_cents, 1500)
                self.assertIn(MEAL_TIME_REQUIRED, run.issues)
                self.assertIsNone(run.blocks)
                self.assertEqual(run.iterations, 0)

    def test_natural_language_keeps_manual_rows_and_flags_conflicting_times(self):
        task = Scheduler("2026-12-07T07:00", "2026-12-07T22:30", [block("manual-math", "09:00", "11:00")],
                         [], [], 1000, [], {"manual-math": ("Math", "Class")})
        for start, end, approved in (("09:00", "11:00", True), ("10:00", "12:00", False)):
            with self.subTest(start=start):
                client = Mock()
                client.chat.completions.create.side_effect = [
                    extracted([{"title": "Math class", "category": "Class", "start": start, "end": end}]),
                    tool_reply(), schedule_reply([block("recovery", "11:00", "11:30")]),
                ]
                run = run_agent(client, "test-model", task, preferences=f"Math class {start}–{end}")
                self.assertEqual(run.blocks is not None, approved)
                self.assertEqual(run.task.commitments, task.commitments)
                if not approved:
                    self.assertIn("conflicts", run.issues[0])
                    self.assertEqual(run.iterations, 0)
