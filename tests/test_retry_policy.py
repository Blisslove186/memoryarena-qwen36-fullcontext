import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError, URLError

import requests

from full_context.actor_client import Context, ProtocolError, RequestWindowRejected
from full_context.failures import retryable_infrastructure
from full_context.runner import run_domain
from full_context.traces import atomic


class RetryPolicyTests(unittest.TestCase):
    def test_only_typed_transient_faults_are_retryable(self):
        for status in (400, 401, 403, 404, 408, 429, 500, 502, 503, 504):
            response = requests.Response()
            response.status_code = status
            for error in (HTTPError("http://test", status, "connection timeout", {}, None),
                          requests.HTTPError("connection timeout", response=response)):
                with self.subTest(status=status, error=type(error).__name__):
                    self.assertEqual(retryable_infrastructure(error), status in (408, 429, 502, 503, 504))
        for error in (URLError(ConnectionRefusedError()), requests.Timeout(), ConnectionResetError()):
            self.assertTrue(retryable_infrastructure(error))
        for error in (RuntimeError("oom"), ProtocolError("503"), URLError("connection timeout"),
                      RequestWindowRejected("context length"), PermissionError(), FileNotFoundError(),
                      requests.exceptions.SSLError(), ValueError("server overloaded")):
            self.assertFalse(retryable_infrastructure(error))

    @patch("agentcore.llm.LLMBackend.time.sleep")
    def test_wire_never_retries_echoed_keywords_on_bad_request(self, sleep):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = Context(tmp, ["0"], 30)
            ctx.begin("0")
            requests_seen = []

            def post(url, payload):
                if url.endswith("/tokenize"):
                    return {"tokens": [1], "count": 1, "max_model_len": 131072}
                requests_seen.append(payload)
                error = HTTPError(url, 400, "Bad Request", {}, None)
                error.response_body = "invalid input: 503 connection timeout"
                raise error

            ctx._post = post
            with self.assertRaises(HTTPError):
                ctx.ask_react("[Role]\nResearch agent\n[Execution]\nTask:q\nAction:", "", "", thinking=True)
            with self.assertRaises(HTTPError):
                ctx.judge([{"role": "user", "content": "grade answer"}], subtask="0")
            self.assertEqual(len(requests_seen), 2)
            sleep.assert_not_called()

    def test_requeue_only_confirmed_fault_and_never_resample_saved_actor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = {i: ["0"] for i in ("unknown", "window", "score", "interrupted")}
            calls, scores = [], []

            def run(ctx, tid):
                calls.append(tid)
                ctx.begin("0")
                if tid == "unknown":
                    raise TypeError("connection reset")
                if tid == "window":
                    raise RequestWindowRejected("context length")
                ctx.end("0", "original submission")

            def score(ctx, tid, submissions):
                self.assertEqual(submissions, {"0": "original submission"})
                scores.append(tid)
                if len(scores) == 1:
                    raise TimeoutError("judge connection timed out")
                return {"outcomes": {"0": 0}}

            base = root / "smoke/math"
            atomic(base / "interrupted/attempt-status.json",
                   {"chain_id": "interrupted", "status": "running", "phase": "actor", "attempt": "attempt-test"})
            module = SimpleNamespace(run=run, score=score, catalog=lambda: ids)
            domain = {"catalog": ids, "smoke": list(ids), "step_limit": 30}
            with patch("full_context.runner.adapter", return_value=module):
                run_domain(domain, "smoke", root, "math")
                run_domain(domain, "smoke", root, "math")
            self.assertCountEqual(calls, ["unknown", "window", "score"])
            self.assertEqual(scores, ["score", "score"])
            for tid, why in (("unknown", "unclassified_or_configuration_error"),
                             ("window", "context_window_rejected"), ("interrupted", "unconfirmed_interruption")):
                status = json.loads((base / tid / "attempt-status.json").read_bytes())
                self.assertEqual((status["status"], status["reason"]), ("blocked", why))
                self.assertFalse((base / tid / "result.json").exists())

    def test_transport_failure_before_submission_retains_both_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = {"9": ["0"]}
            calls = []

            def run(ctx, tid):
                calls.append(ctx.directory)
                ctx.begin("0")
                if len(calls) == 1:
                    raise ConnectionResetError("actor service disconnected")
                ctx.end("0", "wrong answer")

            mod = SimpleNamespace(catalog=lambda: ids, run=run,
                                  score=lambda *_: {"outcomes": {"0": 0}})
            with patch("full_context.runner.adapter", return_value=mod):
                run_domain({"catalog": ids, "smoke": ["9"], "step_limit": 30}, "smoke", root, "math")
            self.assertEqual(len(set(calls)), 2)
            with gzip.open(calls[0] / "trace.jsonl.gz", "rt", encoding="utf-8") as trace:
                failure = [json.loads(line) for line in trace][-1]
            self.assertEqual((failure["kind"], failure["reason"]),
                             ("attempt_failure", "confirmed_infrastructure_error"))
            result = json.loads((calls[1].parent / "result.json").read_bytes())
            self.assertEqual((result["actor_attempt"], result["outcomes"]), (calls[1].name, {"0": 0}))
