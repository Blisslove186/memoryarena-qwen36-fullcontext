import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from full_context.actor_client import Context, ProtocolError, WindowExhausted
from full_context.runner import rescore_search, run_chain, load
from full_context.scoring import summarize


class ProtocolTests(unittest.TestCase):
    def test_search_dual_scoring_reuses_primary_attempt_and_submissions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "formal" / "search" / "7"
            ids = ["0", "1"]
            domain = {"catalog": {"7": ids}, "formal": ["7"], "step_limit": 30}
            manifest = {"domains": {"search": domain}}
            actor_calls, scores = [], []

            def run(ctx, task_id):
                actor_calls.append(task_id)
                for subtask in ids:
                    ctx.begin(subtask)
                    ctx.end(subtask, {"answer": f"Exact Answer: answer {subtask}"})

            def score(ctx, task_id, submissions, *, mode="qwen"):
                scores.append((mode, submissions))
                return {"scorer": mode, "outcomes": {"0": 1, "1": int(mode == "qwen")}}

            def metadata(chain_ids):
                return {
                    tid: {sid: {"question": f"question {sid}"} for sid in subids}
                    for tid, subids in chain_ids.items()
                }

            search = SimpleNamespace(run=run, score=score, comparison_metadata=metadata)
            run_chain(search, folder, "7", ids, 30)
            primary_before = (folder / "result.json").read_bytes()
            saved_before = (folder / "submissions.json").read_bytes()
            with patch("full_context.runner.adapter", return_value=search):
                rescore_search(manifest, "formal", root, "mage-match")
                rescore_search(manifest, "formal", root, "mage-match")
            primary = load(folder / "result.json")
            secondary = load(folder / "score-mage-match.json")
            self.assertEqual(actor_calls, ["7"])
            self.assertEqual([mode for mode, _ in scores], ["qwen", "mage-match"])
            self.assertEqual(scores[0][1], scores[1][1])
            self.assertEqual(primary["actor_attempt"], secondary["actor_attempt"])
            self.assertEqual(
                primary["submissions_sha256"], hashlib.sha256(saved_before).hexdigest()
            )
            self.assertEqual(
                primary["submissions_sha256"], secondary["submissions_sha256"]
            )
            self.assertEqual((folder / "result.json").read_bytes(), primary_before)
            self.assertEqual((folder / "submissions.json").read_bytes(), saved_before)
            self.assertEqual(secondary["outcomes"], {"0": 1, "1": 0})
            comparison = load(root / "formal" / "search-comparison.json")
            self.assertEqual(comparison["summary"]["subtasks"]["disagreement"], 1)

    def test_partial_scoring_retains_valid_verdict_and_actor_attempt(self):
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
            self.assertEqual(final["outcomes"], {"1": 1, "2": 1})
            self.assertEqual(final["verdict_attempts"]["1"], first["score_attempt"])
            self.assertEqual(final["judge_tokens"], 20)

    def test_judge_transport_error_records_missing_verdict(self):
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
                request, failure = (json.loads(line) for line in log)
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
                    usage=dict(prompt_tokens=100000, total_tokens=100009),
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

    def test_overflow_checkpoint_and_same_actor_regrade(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = ["1", "2", "3"]
            calls = []

            def actor(c, tid):
                calls.append(tid)
                c.begin("1")
                c.end("1", "a")
                c.begin("2")
                raise WindowExhausted()

            def score(c, tid, submissions):
                self.assertEqual(submissions, {"1": "a", "2": None, "3": None})
                return {"outcomes": {"1": 1, "2": 0, "3": 0}}

            module = SimpleNamespace(run=actor, score=score)
            for _ in range(2):
                self.assertEqual(
                    run_chain(module, folder, "9", ids, 30)["window_zero"], ["2", "3"]
                )
            run_chain(
                module, folder, "9", ids, 30, score_only=True, score_name="alternate"
            )
            self.assertEqual(calls, ["9"])
            self.assertEqual(
                load(folder / "alternate.json")["actor_attempt"],
                load(folder / "result.json")["actor_attempt"],
            )

    def test_unscored_and_macro(self):
        cohorts = {"one": ["0"], "two": ["0", "1", "2"]}
        data = {
            "one": {"outcomes": {"0": 1}},
            "two": {"outcomes": {"0": 0, "1": 0, "2": 0}},
        }
        full = summarize("math", cohorts, data)
        self.assertEqual(full["PS"], 0.5)
        self.assertEqual(full["micro_PS"], 0.25)
        del data["two"]
        partial = summarize("math", cohorts, data)
        self.assertIsNone(partial["PS"])
        self.assertIsNone(partial["SR"])
        self.assertEqual(partial["expected_subtasks"], 4)
