import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from full_context.adapters.mage_react import load_mage_module, run_subtask


@unittest.skipUnless(os.getenv("MAGE_ROOT"), "requires pinned MAGE BaseAgent")
class ModelActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        load_mage_module("math", "agentcore.agents.BaseAgent")

    def rollout(self, responses, tools=()):
        responses = list(responses)
        script = iter(responses)
        events, prompts = [], []

        def ask(prompt, previous, current, *, thinking):
            prompts.append(prompt)
            return next(script)

        ctx = SimpleNamespace(ask_react=ask, last_finish_reason="stop")
        ctx.event = lambda kind, **fields: events.append(fields)
        result = run_subtask(ctx, instruction="a small task", role="agent",
                             actions=list(tools), previous=[], max_steps=len(responses))
        return result, events, prompts

    def test_model_errors_are_visible_and_cost_one_step_each(self):
        script = [
            'Finish[{"response": 14}]', 'Finish[{"response": null}]',
            'Finish[{"response": {"answer":"wrong type"}}]', 'Finish[{}]',
            'Finish[{"response":"extra","other":true}]', 'Think[{"other":"x"}]',
            'Unknown[{}]', 'not an action', 'Finish[{"response":"actual answer"}]',
        ]
        (answer, stop, trace), events, prompts = self.rollout(script)
        self.assertEqual((answer, stop), ("actual answer", "finish"))
        self.assertEqual(len(prompts), len(script))
        self.assertEqual([event["input_status"] for event in events],
                         ["invalid_parameters"] * 6 + ["unknown_action", "parse_error", "dispatched"])
        self.assertEqual(events[2]["parameters"], {"response": {"answer": "wrong type"}})
        for i, event in enumerate(events[:6]):
            self.assertIn("Wrong action parameters:", event["observation"])
            self.assertIn(event["observation"], prompts[i + 1])
            self.assertIn(event["observation"], trace)

    def test_step_budget_exhausted_without_fabricating_a_finish(self):
        (answer, stop, _), events, _ = self.rollout(['Finish[{"response": []}]'] * 2)
        self.assertEqual((answer, stop), ("", "step_limit"))
        self.assertEqual([e["input_status"] for e in events], ["invalid_parameters"] * 2)

    def test_nonserializable_decoded_args_remain_regular_invalid_steps(self):
        replies = [
            'Finish[{"response":1e900}]', r'Finish[{"response":"\ud800"}]',
            'Finish[{"response":"\ud800"}]', 'invalid \ud800 action',
            'Finish[{"response":' + '[' * 1800 + '0' + ']' * 1800 + '}]',
            'Finish[{"response":"ok"}]',
        ]
        (answer, reason, _), events, prompts = self.rollout(replies)
        self.assertEqual((answer, reason, len(prompts)), ("ok", "finish", 6))
        statuses = [e["input_status"] for e in events]
        self.assertEqual(statuses[:4], ["parse_error"] * 4)
        # Python JSON decoders have different nesting limits. If the parser
        # accepts this object, Finish's response-type check still rejects it.
        self.assertIn(statuses[4], ("parse_error", "invalid_parameters"))
        self.assertEqual(statuses[5], "dispatched")
        for event in events:
            event["name"].encode("utf-8")

    def test_valid_call_propagates_internal_tool_failure(self):
        class Broken:
            action_name, action_desc, params_doc = "read", "read a string", {"text": "string"}

            def __call__(self, text):
                raise TypeError("internal fixture failure")

        with self.assertRaisesRegex(RuntimeError, "read tool execution failed") as failure:
            self.rollout(['read[{"text":"valid input"}]'], [Broken()])
        self.assertIsInstance(failure.exception.__cause__, TypeError)

    def test_native_decoder_nesting_exception_uses_normal_invalid_observation(self):
        import json
        original = json.loads

        def decode(candidate, *args, **kwargs):
            if isinstance(candidate, str) and "DEPTH_FIXTURE" in candidate:
                raise RecursionError("decoder maximum depth")
            return original(candidate, *args, **kwargs)

        with patch("agentcore.agents.agent_utils.json.loads", side_effect=decode):
            (answer, stop, _), events, prompts = self.rollout([
                'Finish[{"response":"DEPTH_FIXTURE"}]', 'Finish[{"response":"ok"}]',
            ])
        self.assertEqual((answer, stop), ("ok", "finish"))
        self.assertEqual(events[0]["input_status"], "parse_error")
        self.assertIn(events[0]["observation"], prompts[1])
