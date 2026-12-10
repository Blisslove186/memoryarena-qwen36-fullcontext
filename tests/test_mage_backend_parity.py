import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from full_context.actor_client import Context, RequestWindowRejected


PROMPT = "[Role]\nResearch agent\n[Execution]\nTask:Question\nAction:"


def rendered(count):
    return {"count": count, "tokens": [42] * count, "max_model_len": 131072}


def response(text, count, generation):
    return {
        "usage": {
            "prompt_tokens": count,
            "completion_tokens": generation,
            "total_tokens": count + generation,
        },
        "prompt_token_ids": [42] * count,
        "choices": [{"message": {"role": "assistant", "content": text}}],
    }


class MageBackendParityTests(unittest.TestCase):
    @patch("agentcore.llm.LLMBackend.time.sleep")
    def test_reference_run_receives_system_prompt_and_retries_confirmed_rate_limit(
        self, sleep
    ):
        from agentcore.llm.LLMBackend import VLLMLLM

        with TemporaryDirectory() as temp:
            ctx = Context(temp, ["0"], 30)
            attempts = []
            invocations = []
            run_reference = VLLMLLM.run

            def traced_run(backend, prompt, system_prompt=None):
                invocations.append((prompt, system_prompt))
                return run_reference(backend, prompt, system_prompt)

            def post(url, body):
                if url.endswith("/tokenize"):
                    return rendered(2)
                attempts.append(body)
                if len(attempts) == 1:
                    error = HTTPError(url, 429, "Too Many Requests", {}, None)
                    error.response_body = '{"error":{"message":"Rate limit exceeded"}}'
                    raise error
                result = response(" actual verdict ", 2, 3)
                result["choices"][0]["message"]["reasoning_content"] = "analysis"
                return result

            ctx._post = post
            system = "Use the exact judging rubric."
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": "submission"},
            ]
            with patch.object(VLLMLLM, "run", new=traced_run):
                self.assertEqual(ctx.judge(messages), "actual verdict")
            self.assertEqual(invocations, [("submission", system)])
            self.assertEqual(
                [request["messages"] for request in attempts], [messages, messages]
            )
            sleep.assert_called_once_with(30)
            self.assertEqual(ctx.totals, {"actor": 0, "judge": 5})

    def test_upstream_stop_think_extraction_and_actor_only_usage(self):
        with TemporaryDirectory() as temp:
            ctx = Context(temp, ["0"], 30)
            ctx.begin("0")
            seen = []

            def post(url, payload):
                if url.endswith("/tokenize"):
                    return rendered(2)
                seen.append(payload)
                return response("  <think>analysis</think>  decision  ", 2, 11)

            ctx._post = post
            self.assertEqual(ctx.ask_react(PROMPT, "", "", thinking=False), "decision")
            self.assertEqual(
                ctx.judge([{"role": "user", "content": "grade"}]), "decision"
            )
            actor, judge = seen
            self.assertEqual(actor["stop"], ["\nObservation: "])
            self.assertFalse(
                {"temperature", "top_p", "top_k", "seed", "max_tokens"} & actor.keys()
            )
            self.assertEqual(judge["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(judge["max_completion_tokens"], 65536)
            self.assertNotIn("stop", judge)
            self.assertEqual(
                [judge[k] for k in ("temperature", "top_p", "seed")], [0, 1, 2026]
            )
            self.assertEqual(
                ctx.actor_usage,
                {
                    "num_calls": 1,
                    "total_prompt_tokens": 2,
                    "total_completion_tokens": 11,
                    "total_tokens": 13,
                },
            )
            self.assertEqual(ctx.totals, {"actor": 13, "judge": 13})

    def test_fixed_output_at_window_boundary_records_http_rejection(self):
        with TemporaryDirectory() as temp:
            ctx = Context(temp, ["0"], 30)
            ctx.begin("0")
            count = 65537
            calls = []

            def post(url, body):
                if url.endswith("/tokenize"):
                    return rendered(count)
                calls.append(body)
                if count == 65536:
                    return response("action", count, 1)
                error = HTTPError(url, 400, "Bad Request", {}, None)
                error.response_body = '{"error":{"message":"This model\'s maximum context length is 131072 tokens."}}'
                raise error

            ctx._post = post
            with self.assertRaises(RequestWindowRejected):
                ctx.ask_react(PROMPT, "", "", thinking=True)
            self.assertEqual(ctx.actor_usage["num_calls"], 0)
            with gzip.open(
                Path(temp) / "trace.jsonl.gz", "rt", encoding="utf-8"
            ) as stream:
                rejection = [json.loads(line) for line in stream][-1]
            self.assertEqual(rejection["kind"], "actor_window_rejected")
            self.assertEqual(rejection["input_tokens"], 65537)
            self.assertEqual(rejection["http_status"], 400)
            count = 65536
            self.assertEqual(ctx.ask_react(PROMPT, "", "", thinking=True), "action")
            self.assertEqual(len(calls), 2)
            for body in calls:
                self.assertEqual(body["max_completion_tokens"], 65536)
                self.assertNotIn("truncate_prompt_tokens", body)
                self.assertNotIn("stop", body)

    @patch("agentcore.llm.LLMBackend.time.sleep")
    def test_connection_retry_reuses_request_and_counts_single_accepted_answer(
        self, sleep
    ):
        with TemporaryDirectory() as temp:
            ctx = Context(temp, ["0"], 30)
            ctx.begin("0")
            calls = []

            def post(url, payload):
                if url.endswith("/tokenize"):
                    return rendered(1)
                calls.append(payload)
                if len(calls) < 3:
                    raise TimeoutError("connection timed out")
                return response("action", 1, 2)

            ctx._post = post
            self.assertEqual(ctx.ask_react(PROMPT, "", "", thinking=True), "action")
            self.assertEqual(calls, [calls[0]] * 3)
            self.assertEqual([c.args for c in sleep.call_args_list], [(30,), (30,)])
            self.assertEqual(ctx.actor_usage["num_calls"], 1)
            self.assertEqual(ctx.steps, 1)


if __name__ == "__main__":
    unittest.main()
