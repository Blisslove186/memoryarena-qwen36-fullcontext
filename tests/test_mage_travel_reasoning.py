"""Offline controls for the MAGE-based Travel, Math and Physics adapters."""

import os
import re
import unittest
from unittest.mock import patch

from full_context.adapters import reasoning_mage, travel_mage
from full_context.adapters.mage_react import load_mage_module


class Replay:
    def __init__(self, actions):
        self.actions = iter(actions)
        self.events, self.prompts, self.submissions, self.ends = [], [], {}, {}
        self.forced_zero = set()
        self.last_finish_reason = "stop"

    def begin(self, sid):
        self.sid = sid

    def ask_react(self, prompt, history, current_trace, *, thinking):
        self.prompts.append((self.sid, prompt, history, current_trace, thinking))
        return next(self.actions)

    def event(self, kind, **fields):
        self.events.append((kind, fields))

    def end(self, sid, submission, **fields):
        self.submissions[sid], self.ends[sid] = submission, fields


@unittest.skipUnless(os.getenv("MAGE_ROOT"), "needs the pinned MAGE checkout")
class TestMageTravelReasoning(unittest.TestCase):
    def test_malformed_code_or_symbolic_action_leaves_both_formal_domains_running(self):
        row = {"questions": ["Compute the result."], "backgrounds": [""], "answers": ["17"]}
        for kind in ("math", "physics"):
            with self.subTest(kind=kind):
                ctx = Replay(['CodeExecutor[{"code":["print(17)"]}]',
                              'SymbolicReasoning[{"reasoning":{"value":"x"}}]',
                              'Finish[{"response":14}]', 'Finish[{"response":"17"}]'])
                with patch.object(reasoning_mage.reasoning, "row_for", return_value=row):
                    reasoning_mage.run(ctx, "example", kind)
                self.assertEqual(ctx.submissions, {"0": "17"})
                self.assertEqual(len(ctx.prompts), 4)
                self.assertEqual([fields["input_status"] for event, fields in ctx.events if event == "mage_action"],
                                 ["invalid_parameters"] * 3 + ["dispatched"])

    def test_reasoning_replays_observation_and_wrong_finish(self):
        for kind in ("math", "physics"):
            with self.subTest(kind=kind):
                row = {
                    "questions": ["What is x+x?", "Use the earlier value."],
                    "backgrounds": ["x is real.", "EARLY-HIDDEN-LATE-BACKGROUND"],
                    "answers": ["OFFLINE-GOLD-ONE", "OFFLINE-GOLD-TWO"],
                }
                ctx = Replay(
                    [
                        'SymbolicReasoning[{"reasoning":"Keep the verified expression.", "expr":"x+x"}]',
                        'Finish[{"response":"wrong-answer-preserved"}]',
                        'Finish[{"response":"2x"}]',
                    ]
                )
                with patch.object(
                    reasoning_mage.reasoning, "row_for", return_value=row
                ):
                    reasoning_mage.run(ctx, "example", kind)
                first = ctx.prompts[0][1]
                last = ctx.prompts[-1][1]
                for unwanted in (
                    "EARLY-HIDDEN-LATE-BACKGROUND",
                    "OFFLINE-GOLD",
                    "Backtrace",
                    "Store",
                ):
                    self.assertNotIn(unwanted, first)
                self.assertIn("EARLY-HIDDEN-LATE-BACKGROUND", last)
                self.assertNotIn("OFFLINE-GOLD", last)
                self.assertIn(ctx.ends["0"]["mage_react_trace"], last)
                self.assertIn("wrong-answer-preserved", last)
                sym_observation = next(
                    d["observation"]
                    for k, d in ctx.events
                    if k == "mage_action" and d["name"] == "SymbolicReasoning"
                )
                self.assertIn("$2 x$", sym_observation)
                self.assertIn(sym_observation, ctx.prompts[-1][2])
                self.assertEqual(
                    ctx.submissions, {"0": "wrong-answer-preserved", "1": "2x"}
                )

    def test_reasoning_renders_source_background_at_each_original_position(self):
        first, later = "First calibration premise.", "Additional boundary premise."
        preamble = "% filtered source comment\n"
        row = {
            "questions": [f"Question {i}" for i in range(5)],
            "backgrounds": [preamble + first, "", first, later, preamble],
            "answers": [f"Reference {i}" for i in range(5)],
        }
        actor_blocks = [[first], [], [first], [later], []]
        judge_blocks = [[first], [first], [first], [first, later], [first, later]]
        background_pattern = r"=== BACKGROUND ===\n(.*?)\n=== END BACKGROUND ==="
        for kind in ("math", "physics"):
            with (
                self.subTest(kind=kind),
                patch.object(reasoning_mage.reasoning, "row_for", return_value=row),
            ):
                ctx = Replay(['Finish[{"response":"scripted submission"}]'] * 5)
                reasoning_mage.run(ctx, "background-control", kind)
                previous_blocks = []
                self.assertEqual(len(ctx.prompts), len(actor_blocks))
                for index, (sid, prompt, history, _, _) in enumerate(ctx.prompts):
                    self.assertEqual(sid, str(index))
                    execution = prompt.split("\n[Execution]\nTask:", 1)[1]
                    self.assertTrue(execution.startswith(history))
                    current = execution[len(history) :]
                    self.assertEqual(
                        re.findall(background_pattern, history, re.S), previous_blocks
                    )
                    self.assertEqual(
                        re.findall(background_pattern, current, re.S),
                        actor_blocks[index],
                    )
                    self.assertNotIn("filtered source comment", execution)
                    previous_blocks.extend(actor_blocks[index])

                ctx.base = "http://judge.example.test/v1"
                ctx.last_judge_unavailable = False
                judge_backgrounds = {}

                def judge(messages, *, subtask):
                    prompt = messages[-1]["content"]
                    section = prompt.split("### Background\n", 1)[1]
                    judge_backgrounds[subtask] = section.split(
                        "\n\n### Question Context", 1
                    )[0]
                    return "CORRECT"

                ctx.judge = judge
                reasoning_mage.score(ctx, "background-control", ctx.submissions, kind)
                self.assertEqual(
                    judge_backgrounds,
                    {
                        str(i): "\n\n".join(parts)
                        for i, parts in enumerate(judge_blocks)
                    },
                )

    def test_pinned_judge_handles_empty_predictions_unavailable_calls_and_cache(self):
        row = {"questions": ["q"] * 8, "backgrounds": [""] * 8, "answers": ["x"] * 8}
        ctx = Replay([])
        ctx.base = "http://judge.example.test/v1"
        calls = []

        def judge(messages, *, subtask):
            calls.append(subtask)
            ctx.last_judge_unavailable = subtask == "2"
            return {
                "0": "CORRECT\nVerdict: INCORRECT because the units differ.",
                "1": "",
                "2": "",
                "3": "INCORRECT",
                "6": "CORRECT",
            }[subtask]

        ctx.judge = judge
        answers = {"0": "x", "1": "x", "2": "$x$", "3": "", "6": "x", "7": "x"}
        for kind in ("math", "physics"):
            with (
                self.subTest(kind=kind),
                patch.object(reasoning_mage.reasoning, "row_for", return_value=row),
            ):
                calls.clear()
                scores = reasoning_mage.score(ctx, "test", answers, kind)
                self.assertEqual(calls, ["0", "1", "2", "3", "6"])
                self.assertEqual(
                    list(scores["outcomes"].values()), [0, 0, 1, 0, None, None, 1, 1]
                )
                self.assertEqual(
                    scores["judge_status"]["2"], "judge_unavailable_string_fallback"
                )
                self.assertEqual(scores["judge_status"]["7"], "judge_cache_hit")
                self.assertEqual(scores["answer_pairs"]["3"], ["x", ""])
                self.assertEqual(scores["answer_pairs"]["5"], ["x", None])
                self.assertNotIn("mage_outcomes", scores)

    def test_python_requires_external_worker(self):
        actions = load_mage_module("math", "math_actions")
        with patch.dict(os.environ, {"MAGE_CODE_SOCKET": ""}):
            action = reasoning_mage._isolated_code_action(actions)
            self.assertEqual(
                action.action_name, actions.CodeExecutorAction().action_name
            )
            with self.assertRaisesRegex(RuntimeError, "MAGE_CODE_SOCKET"):
                action(code="print(2 + 2)")

    @unittest.skipUnless(
        os.getenv("MAGE_TRAVEL_CSV") and os.getenv("MEMORYARENA_TASKS_DIR"),
        "needs the pinned TravelPlanner CSV and MemoryArena groups",
    )
    def test_travel_selection_and_no_text_only_mutation(self):
        row = travel_mage._rows()["1"]
        count = len(row["questions"])
        ctx = Replay(
            [
                'SelectRestaurant[{"option_id":"restaurant:1:39","day":[], "slot_type":"dinner"}]',
                'Finish[{"response":{"plan":[]}}]',
                'RestaurantSearch[{"city":"Rockford","constraints":{"max_price":' + "9" * 400 + "}}]",
                'RestaurantSearch[{"city":"Rockford"}]',
                'SelectRestaurant[{"option_id":"restaurant:1:39","day":1,"slot_type":"dinner"}]',
                'Finish[{"response":"My first plan."}]',
                *(['Finish[{"response":"I claim the same dish."}]'] * (count - 1)),
            ]
        )
        travel_mage.run(ctx, "1")
        first, second = ctx.submissions["1"], ctx.submissions["2"]
        self.assertEqual([fields["input_status"] for event, fields in ctx.events if event == "mage_action"][:3],
                         ["invalid_parameters"] * 3)
        self.assertTrue(first["completed"])
        self.assertTrue(first["plan_json"][0]["selected_options"])
        self.assertFalse(any(day["selected_options"] for day in second["plan_json"]))
        second_prompt = next(row for row in ctx.prompts if row[0] == "2")
        self.assertIn(ctx.ends["1"]["mage_react_trace"], second_prompt[1])
        self.assertIn(row["base_person"]["query"], second_prompt[1])
        self.assertNotIn(row["base_person"]["query"], second_prompt[2])
        self.assertIn("Coco Bambu", second_prompt[2])
        self.assertIn("restaurant:1:39", second_prompt[2])
        self.assertNotIn("Store", second_prompt[1])

    def test_upstream_scores_actual_partial_selections_and_preserves_missingness(self):
        base = [{"days": 1, "dinner": "Before", "attraction": "Old Square"}]
        gold = [{"days": 1, "dinner": "After", "attraction": "New Square"}]
        row = {"base_person": {"daily_plans": base}, "answers": [gold, gold, base]}
        plan = [
            {
                "days": 1,
                "dinner": "After",
                "attraction": "-",
                "selected_options": {"dinner": {}},
            }
        ]
        saved = {"1": {"turn_index": 0, "plan_json": plan, "completed": False}}
        ctx = Replay([])
        with patch.object(travel_mage, "_rows", return_value={"1": row}):
            result = travel_mage.score(ctx, "1", saved)
        self.assertEqual(result["outcomes"], {"1": 1, "2": None, "3": None})
        self.assertEqual(result["answer_pairs"]["1"], [gold, plan])
        self.assertNotIn("legacy_outcomes", result)
