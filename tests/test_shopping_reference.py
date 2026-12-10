import importlib.util
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from full_context.actor_client import Context, assert_mage_webshop_prompt
from full_context.adapters import shopping_reference as reference


class NativeFixture:
    def __init__(self):
        self.sessions = {}

    def step(self, session, command):
        done = False
        if command == "reset[]":
            self.sessions[session] = {}
            text = "RESET_PAGE_NOT_IN_AUTHOR_PROMPT"
        elif command == "search[fixture]":
            text = "OBSERVATION_FROM_SHOP"
        elif command == "click[FIXTURE_ITEM]":
            self.sessions[session]["asin"] = "FIXTURE_ITEM"
            text = "[Buy Now]"
        elif command == "click[42]":
            text = "Size 42 selected."
        elif command == "click[Buy Now]":
            self.sessions[session]["reward"] = 1
            done, text = True, "PRIVATE_NUMERIC_RECEIPT"
        else:
            raise AssertionError(command)
        return text, int(done), done, 0.0, True


class TestShoppingReference(unittest.TestCase):
    @unittest.skipUnless(
        Path(os.getenv("MAGE_WEBSHOP_SNIPPET", "/study/assets/mage-webshop-reference.py")).is_file(),
        "requires pinned author comment asset",
    )
    def test_model_errors_do_not_finish_or_modify_the_shop_session(self):
        source = reference._reference()
        row = {
            "id": 9,
            "questions": ["*** GLOBAL RULES *** fixture\n" + "-" * 32 + "\nBuy the selected product"],
            "answers": [{"target_asin": "FIXTURE_ITEM"}],
        }
        commands = iter([
            'Finish[{"response":null}]', 'click[{"button":[]}]',
            'search[{"product":"fixture"}]', 'click[{"button":"FIXTURE_ITEM"}]',
            'click[{"button":42}]', 'click[{"button":"Buy Now"}]', 'Finish[{"response":"purchased"}]',
        ])
        prompts = []
        def ask(messages, prior, *, action_chain_text):
            prompts.append(messages[-1]["content"])
            return next(commands)
        with tempfile.TemporaryDirectory() as temp:
            ctx = Context(temp, ["1"], 7)
            ctx.ask_mage = ask
            reference._run_reference(ctx, row, source, NativeFixture(), 7)
            item = ctx.submissions["1"]
        self.assertEqual((item["final_answer"], item["session_reward"]), ("purchased", 1))
        self.assertEqual(len(prompts), 7)
        self.assertIn('Finish[{"response": null}]', prompts[1])
        self.assertIn("Wrong action parameters:", prompts[1])
        self.assertIn('click[{"button": []}]', prompts[2])
        self.assertIn("Size 42 selected.", prompts[5])

    def test_use_recorded_purchase_reward_not_just_visible_asin(self):
        row = {"answers": [{"target_asin": "A"}] * 2}
        submissions = {
            "1": {"session_reward": 0, "session_asin": "A"},
            "2": {"session_reward": 1, "session_asin": "A"},
        }
        with patch.object(reference, "_rows", return_value={"9": row}):
            result = reference.score(None, "9", submissions)
            with self.assertRaisesRegex(
                ValueError, "Missing WebShop session result for 9/2"
            ):
                reference.score(None, "9", {"1": submissions["1"], "2": None})
        self.assertEqual(result["outcomes"], {"1": 0, "2": 1})
        self.assertEqual(result["answer_pairs"]["2"], ["A", "A"])
        self.assertEqual(result["chain_success"], 0)

    @unittest.skipUnless(
        Path(
            os.getenv("MAGE_WEBSHOP_SNIPPET", "/study/assets/mage-webshop-reference.py")
        ).is_file()
        and (
            Path(os.getenv("MAGE_ROOT", "/workspace/MAGE"))
            / "agentcore/agents/BaseAgent.py"
        ).is_file()
        and importlib.util.find_spec("openai"),
        "requires the pinned MAGE checkout, author comment asset, and MAGE dependencies",
    )
    def test_author_loop_real_prompts_and_raw_visible_turns(self):
        source = reference._reference()
        env = NativeFixture()
        row = {
            "id": 9,
            "questions": [
                "prefix *** GLOBAL RULES *** A_CUSTOM_RULE\n" + "-" * 32 + "\n" + goal
                for goal in ("FIRST_GOAL", "NEXT_GOAL")
            ],
            "answers": [
                {"target_asin": "GOLD_PRIVATE"},
                {"target_asin": "SECOND_GOLD_PRIVATE"},
            ],
        }
        actions = [
            'search[{"product":"fixture"}]',
            'click[{"button":"FIXTURE_ITEM"}]',
            'click[{"button":"Buy Now"}]',
            'Finish[{"response":"purchased"}]',
            'click[{"button":"FIXTURE_ITEM"}]',
            'Finish[{"response":"only viewed"}]',
        ]
        scripted = iter(actions)
        calls, ends = [], []
        with tempfile.TemporaryDirectory() as temp:
            ctx = Context(Path(temp), ["1", "2"], 60)
            original_end = ctx.end

            def ask(messages, prior, *, action_chain_text):
                assert_mage_webshop_prompt(messages, prior, action_chain_text)
                calls.append((messages[-1]["content"], list(prior), action_chain_text))
                return next(scripted)

            def end(subtask, submission, **fields):
                ends.append(fields["mage_shopping_trace"])
                original_end(subtask, submission, **fields)

            ctx.ask_mage, ctx.end = ask, end
            reference._run_reference(ctx, row, source, env, 60)
            self.assertEqual(ctx.submissions["1"]["session_reward"], 1)
            self.assertEqual(ctx.submissions["2"]["session_reward"], 0.0)
            # Run the untouched published evaluator too. The only substitutions
            # are the environment, LLM transport, and its unimported finish hook.
            original_prompts = []
            scripted = iter(actions)

            def original_llm(prompt):
                original_prompts.append(prompt)
                return next(scripted)

            with (
                patch.object(source, "Webshop", NativeFixture),
                patch.object(
                    source, "finish_task", lambda *args: args[2:4], create=True
                ),
                redirect_stdout(io.StringIO()),
            ):
                rewards, pairs = source.evaluate_webshop_full_context(
                    row,
                    SimpleNamespace(run=original_llm),
                    SimpleNamespace(max_steps=60, debug=False),
                    Path(temp),
                )
            self.assertEqual(original_prompts, [call[0] for call in calls])
            self.assertEqual(rewards, [1, 0.0])
            self.assertEqual(
                pairs,
                [
                    ("GOLD_PRIVATE", "FIXTURE_ITEM"),
                    ("SECOND_GOLD_PRIVATE", "FIXTURE_ITEM"),
                ],
            )
        self.assertEqual(len(calls), 6)
        self.assertIn("A_CUSTOM_RULE", calls[0][0])
        self.assertIn("[Example]", calls[0][0])
        self.assertEqual(calls[4][1], [ends[0]])
        self.assertEqual(calls[4][2], "")
        self.assertTrue(ends[0].startswith("FIRST_GOAL\n"))
        self.assertIn(ends[0].strip(), calls[4][0])
        self.assertIn("OBSERVATION_FROM_SHOP", calls[4][0])
        for prompt, _, _ in calls:
            self.assertNotIn("GOLD_PRIVATE", prompt)
            self.assertNotIn("PRIVATE_NUMERIC_RECEIPT", prompt)
            self.assertNotIn("RESET_PAGE_NOT_IN_AUTHOR_PROMPT", prompt)
