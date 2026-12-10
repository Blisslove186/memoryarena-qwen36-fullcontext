import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from full_context.actor_client import Context, ProtocolError
from full_context.adapters.mage_react import render_history
from full_context.runner import upstream_reporting, run_chain, run_domain
from full_context.scoring import reference_report
from full_context.traces import atomic
from full_context.verification import verify_stage


class ProtocolTests(unittest.TestCase):
    def test_search_react_payload_and_engineering_history_gate(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            folder = output / "smoke/search/7"
            ctx = Context(folder / "attempt-fixture", ["0", "1"], 30)
            payloads = []
            final = 'Finish[{"response": "wrong but visible"}]'

            def post(url, payload):
                if url.endswith("/tokenize"):
                    return {"count": 1, "tokens": [42], "max_model_len": 131072}
                payloads.append(payload)
                return {
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    "prompt_token_ids": [42],
                    "choices": [{"message": {"content": final, "reasoning": "hidden"}}],
                }

            ctx._post = post
            trace = "Initial question\nAction:" + final + "\nObservation: wrong but visible\n"
            for index, history in enumerate(([], [trace])):
                ctx.begin(str(index))
                prefix = render_history(history)
                prompt = f"[Role]\nResearch agent\n[Execution]\nTask:{prefix}Question {index}\nAction:"
                ctx.ask_react(prompt, prefix, "", thinking=True)
                ctx.end(str(index), "wrong but visible", mage_react_trace=trace)
            atomic(folder / "submissions.json", {"actor_attempt": ctx.directory.name})
            manifest = {"domains": {"search": {"smoke": ["7"]}}}
            verify_stage(manifest, "smoke", output)
            self.assertIn(trace, payloads[1]["messages"][1]["content"])
            self.assertNotIn("hidden", payloads[1]["messages"][1]["content"])
            self.assertEqual(payloads[1]["chat_template_kwargs"], {"enable_thinking": True})
            self.assertNotIn("stop", payloads[1])
            self.assertEqual(payloads[1]["max_completion_tokens"], 65536)
            # Reject each legacy setting independently, including when it only
            # occurs after crossing a subtask boundary.
            path = ctx.directory / "trace.jsonl.gz"
            with gzip.open(path, "rt", encoding="utf-8") as stream:
                original_rows = [json.loads(line) for line in stream]
            for change in ({"chat_template_kwargs": {"enable_thinking": False}},
                           {"stop": ["\nObservation: "]}):
                with self.subTest(change=change):
                    with gzip.open(path, "wt", encoding="utf-8") as stream:
                        for row in original_rows:
                            if row["kind"] == "actor_request" and row["active_subtask"] == "1":
                                row = {**row, "payload": {**row["payload"], **change}}
                            stream.write(json.dumps(row) + "\n")
                    with self.assertRaises(RuntimeError):
                        verify_stage(manifest, "smoke", output)

    def test_unexplained_missing_score_keeps_verdicts_and_blocks_resampling(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = ["1", "2"]
            actor_calls, scoring_calls = [], []

            def actor(ctx, task_id):
                actor_calls.append(task_id)
                for subtask in ids:
                    ctx.begin(subtask)
                    ctx.end(subtask, "answer")

            def score(ctx, task_id, submissions):
                scoring_calls.append(task_id)
                ctx.totals["judge"] = 10
                if len(scoring_calls) == 1:
                    return {"outcomes": {"1": 1, "2": None}}
                return {"outcomes": {"1": 0, "2": 1}}

            adapter = SimpleNamespace(run=actor, score=score)
            first = run_chain(adapter, folder, "9", ids, 30)
            final = run_chain(adapter, folder, "9", ids, 30)
            self.assertEqual(actor_calls, ["9"])
            self.assertEqual(final["actor_attempt"], first["actor_attempt"])
            self.assertEqual(final["outcomes"], {"1": 1, "2": None})
            self.assertEqual(final["verdict_attempts"]["1"], first["score_attempt"])
            self.assertEqual(scoring_calls, ["9"])
            self.assertEqual(final["judge_tokens"], 10)

    @patch("agentcore.llm.LLMBackend.time.sleep")
    def test_judge_transport_error_records_missing_verdict(self, sleep):
        with TemporaryDirectory() as tmp:
            context = Context(tmp, ["1", "2"], 30)
            body = [{"role": "user", "content": "judge the submitted answer"}]

            def post(url, payload):
                if url.endswith("/tokenize"):
                    return {"count": 1, "max_model_len": 131072, "tokens": [3]}
                raise TimeoutError("lost judge response")

            context._post = post
            self.assertEqual(context.judge(body, subtask="2"), "")
            with gzip.open(Path(tmp) / "trace.jsonl.gz", "rt", encoding="utf8") as log:
                request, *retries, failure = (json.loads(line) for line in log)
            self.assertEqual([row["kind"] for row in retries], ["judge_transport_retry"] * 2)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(request["active_subtask"], "2")
            self.assertEqual(failure["kind"], "judge_unavailable")
            self.assertEqual(failure["active_subtask"], "2")
            self.assertEqual(failure["error_type"], "TimeoutError")

    def test_actor_history_window_and_judge(self):
        with TemporaryDirectory() as tmp:
            c = Context(tmp, ["0", "1"], 30)
            sent = []

            def post(url, body):
                if url.endswith("/tokenize"):
                    return dict(count=100000, max_model_len=131072, tokens=[3] * 100000)
                sent.append(body.copy())
                return dict(
                    usage=dict(prompt_tokens=100000, completion_tokens=9, total_tokens=100009),
                    prompt_token_ids=[3] * 100000,
                    choices=[
                        dict(
                            message=dict(
                                role="assistant",
                                content="buy[x]",
                                reasoning_content="private diagnostic",
                            )
                        )
                    ],
                )

            c._post = post
            c.begin("0")
            c.messages.append(dict(role="user", content="remember x"))
            c.messages.append(c.ask(c.messages))
            c.end("0", "buy[x]")
            c.begin("1")
            c.messages.append(dict(role="user", content="next"))
            self.assertEqual(c.ask(c.messages)["content"], "buy[x]")
            self.assertNotIn("reasoning_content", sent[1]["messages"][1])
            self.assertNotIn("temperature", sent[0])
            self.assertEqual(sent[1]["max_tokens"], 31072)
            self.assertRaises(
                ProtocolError, c.ask, [dict(role="user", content="lost prefix")]
            )
            c.judge([dict(role="user", content="judge only")])
            self.assertEqual(
                [sent[-1][k] for k in ("temperature", "top_p", "seed")], [0, 1, 2026]
            )

    def test_actor_error_preserves_trace_without_creating_scores(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            def run(ctx, tid):
                ctx.begin("1")
                ctx.end("1", "visible answer")
                raise RuntimeError("server rejected request")
            result = run_chain(SimpleNamespace(run=run), folder, "9", ["1", "2"], 30)
            self.assertIsNone(result)
            status = json.loads((folder / "attempt-status.json").read_text())
            self.assertEqual(status["status"], "blocked")
            self.assertEqual(status["phase"], "actor")
            self.assertIsNone(run_chain(SimpleNamespace(run=run), folder, "9", ["1", "2"], 30))
            self.assertEqual(len(list(folder.glob("attempt-*/*trace.jsonl.gz"))), 1)
            self.assertFalse((folder / "result.json").exists())
            self.assertFalse((folder / "submissions.json").exists())
            self.assertTrue(list(folder.glob("attempt-*/trace.jsonl.gz")))

    def test_domain_retries_errors_but_never_repeats_a_scored_wrong_answer(self):
        ids = {"1": ["0"], "2": ["0"]}
        calls = dict.fromkeys(ids, 0)

        def run(ctx, tid):
            calls[tid] += 1
            ctx.begin("0")
            if tid == "2" and calls[tid] < 3:
                raise ConnectionError("service unavailable")
            ctx.end("0", "submitted")

        module = SimpleNamespace(catalog=lambda: ids, run=run,
                                 score=lambda *args: {"outcomes": {"0": 0}})
        with TemporaryDirectory() as tmp, patch("full_context.runner.adapter", return_value=module):
            domain = {"catalog": ids, "smoke": list(ids), "step_limit": 30}
            run_domain(domain, "smoke", Path(tmp), "math")
            run_domain(domain, "smoke", Path(tmp), "math")
            self.assertEqual(calls, {"1": 1, "2": 3})

    def test_published_parser_on_complete_and_incomplete_cohort(self):
        ids = {"1": ["1"], "2": ["1", "2", "3"]}
        data = {
            tid: {"outcomes": dict(zip(ids[tid], scores)),
                  "answer_pairs": {i: ["ref", "pred"] for i in ids[tid]},
                  "actor_usage": {"total_prompt_tokens": 20, "total_completion_tokens": 5}}
            for tid, scores in (("1", [1]), ("2", [0, 0, 1]))
        }
        with TemporaryDirectory() as tmp:
            for domain in ("math", "shopping"):
                directory = Path(tmp) / domain
                full = reference_report(directory, domain, ids, data, *upstream_reporting())
                self.assertEqual(full["PS"], 0.5)
                self.assertEqual(full["SR"], 1.0 if domain == "math" else 0.5)
                self.assertEqual(full["mean_actor_tokens_per_chain"], 25)
                partial = reference_report(directory, domain, ids, {"1": data["1"]}, *upstream_reporting())
                self.assertIsNone(partial["SR"])
                self.assertIsNone(partial["PS"])
                self.assertEqual(partial["expected_subtasks"], 4)
                self.assertEqual(partial["scored_subtasks"], 1)
