import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from full_context.actor_client import Context
from full_context.traces import atomic, event
from full_context.webshop_exposure import audit_chain, write_stage_report


SUCCESS = "CURRENT WEB PAGE: {Result: [Success]}"
FALSE = "CURRENT WEB PAGE: {Result: [False]}"


class Attempt:
    """Record the reference runner's visible action notation and event order."""

    def __init__(self, folder, name):
        self.path = folder / name
        self.path.mkdir(parents=True)
        self.previous = []
        event(self.path, "chain_start", chain_id=folder.name)

    def begin(self, sid):
        self.sid, self.step, self.current = sid, 0, ""
        event(self.path, "begin", active_subtask=sid, step=0)

    def request(self, *, confirmed=True, transport_retry=False, altered=None):
        self.step += 1
        past = ""
        if self.previous:
            past = (
                "[Current Purchases so far (shopping traces for early bought products of current attempt)]\n"
                + "\n".join(s.strip() for s in self.previous)
                + "\n[End of Current Purchases]\n"
            )
        prompt = (
            f"[Examples]\nObservation: {FALSE}\n[Execution]\nTask:{past}The current task:\n"
            f"Choose product {self.sid}\n{self.current}Action:"
        )
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt if altered is None else altered},
        ]
        self.log(
            "actor_request",
            input_tokens=2,
            payload={"messages": messages},
            mage_webshop_history={
                "current_action_chain": self.current,
                "previous_traces": self.previous,
            },
        )
        if transport_retry:
            self.log("actor_transport_retry", failed_attempt=1)
        if confirmed:
            self.log(
                "actor_response",
                response={
                    "usage": {"prompt_tokens": 2},
                    "prompt_token_ids": [11, 12],
                    "choices": [{"message": {"content": "Action", "reasoning": FALSE}}],
                },
            )
            event(
                self.path,
                "decision",
                filename="step-evidence.jsonl.gz",
                active_subtask=self.sid,
                step=self.step,
            )

    def log(self, kind, **data):
        event(self.path, kind, active_subtask=self.sid, step=self.step, **data)

    def action(self, name, params, observation):
        self.log(
            "shopping_step",
            action=name,
            parameters=params,
            observation=observation,
            valid=True,
            session=f"bundle-42/{self.sid}",
        )
        self.current += (
            f"Action:{name}[{json.dumps(params)}]\nObservation: {observation}\n"
        )

    def buy_and_observe(self, verdict):
        self.request()
        self.action("click", {"button": "Buy Now"}, "shopping is finished.")
        self.request()
        self.action("click", {"button": "item"}, verdict)

    def end(self):
        fragment = f"Choose product {self.sid}\n{self.current}"
        self.log("end", mage_shopping_trace=fragment)
        self.previous.append(fragment)


def save_actor(folder, attempt, ids):
    atomic(
        folder / "submissions.json",
        {
            "chain_id": folder.name,
            "expected": ids,
            "actor_attempt": attempt.path.name,
            "submissions": {
                sid: {"final_answer": SUCCESS, "session_reward": 1} for sid in ids
            },
        },
    )


class WebshopExposureTests(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("MAGE_ROOT")
        and Path(os.getenv("MAGE_WEBSHOP_SNIPPET", "")).is_file(),
        "requires the pinned MAGE checkout and author reference snippet",
    )
    def test_reference_terminal_page_to_checked_request_across_subtasks(self):
        from jinja2 import Environment
        from full_context.adapters import shopping_reference

        source = shopping_reference._reference()
        import webshop_env

        template = Path(os.environ["MAGE_ROOT"]) / (
            "benchmark/webshop/WebShopEnv/web_agent_site/templates/done_page.html"
        )
        html = (
            Environment()
            .from_string(template.read_text(encoding="utf-8"))
            .render(
                url_for=lambda *_args, **_kw: "",
                reward=0.0,
                progress_reward=0.0,
                goal={},
                options={},
                mturk_code="test",
            )
        )
        row = {
            "id": 42,
            "answers": [{"target_asin": "GOLD"}] * 2,
            "questions": [
                f"*** GLOBAL RULES *** Choose an item.\n{'-' * 32}\nProduct {i}"
                for i in (1, 2)
            ],
        }
        actions = iter(
            [
                'search[{"product":"item"}]',
                'click[{"button":"ASIN"}]',
                'click[{"button":"Buy Now"}]',
                'click[{"button":"ASIN"}]',
                'Finish[{"response":"Done"}]',
                'Finish[{"response":"Done"}]',
            ]
        )
        env = source.Webshop()
        native_page = env.webshop_text

        def page(**state):
            if state["page_type"] == "end":
                return native_page(**state)
            if state["page_type"] == "search":
                return "[ASIN]", {"asins": ["ASIN"]}
            return "[Search]" if state["page_type"] == "init" else "[Buy Now]", {}

        def post(url, payload):
            if url.endswith("/tokenize"):
                return {"tokens": [1, 2], "count": 2, "max_model_len": 131072}
            return {
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 1,
                    "total_tokens": 3,
                },
                "prompt_token_ids": [1, 2],
                "choices": [
                    {"message": {"content": next(actions)}, "finish_reason": "stop"}
                ],
            }

        with TemporaryDirectory() as root:
            folder = Path(root) / "42"
            ctx = Context(folder / "attempt-real", ["1", "2"], 60)
            ctx.event("chain_start", chain_id="42")
            with (
                patch.object(env, "webshop_text", side_effect=page),
                patch.object(
                    webshop_env.requests, "get", return_value=SimpleNamespace(text=html)
                ),
                patch.object(ctx, "_post", side_effect=post),
            ):
                shopping_reference._run_reference(ctx, row, source, env, 60)
            atomic(
                folder / "submissions.json",
                {
                    "chain_id": "42",
                    "actor_attempt": ctx.directory.name,
                    "expected": ["1", "2"],
                    "submissions": ctx.submissions,
                },
            )
            report = audit_chain(folder)
        self.assertTrue(report["accepted_audited"], report)
        attempt = report["attempts"]["attempt-real"]
        self.assertEqual(
            [(s["id"], s["verdict"]) for s in attempt["sources"]], [("1:4", "False")]
        )
        self.assertEqual(
            [(r["subtask"], r["step"], r["status"]) for r in attempt["requests"]],
            [("1", 5, "confirmed"), ("2", 1, "confirmed")],
        )

    def test_sources_follow_real_history_and_confirmed_requests_within_and_across_subtasks(
        self,
    ):
        with TemporaryDirectory() as root:
            folder = Path(root) / "42"
            actor = Attempt(folder, "attempt-accepted")
            actor.begin("1")
            actor.buy_and_observe(SUCCESS)
            actor.request(transport_retry=True)
            # Neither an actor-written lookalike nor a Finish echo is native feedback.
            actor.action("Finish", {"response": FALSE}, FALSE)
            actor.end()
            actor.begin("2")
            actor.buy_and_observe(FALSE)
            actor.end()  # No request can see the second source.
            actor.log("mage_webshop_offline_result", rewards=[1, 0])
            save_actor(folder, actor, ["1", "2"])
            atomic(
                folder / "result.json",
                {
                    "actor_attempt": actor.path.name,
                    "outcomes": {"1": 1, "2": 0},
                    "verdict_attempts": {
                        "1": "attempt-rescore",
                        "2": "attempt-rescore",
                    },
                },
            )
            (folder / "attempt-rescore").mkdir()

            failed = Attempt(folder, "attempt-failed")
            failed.begin("1")
            failed.buy_and_observe(FALSE)
            failed.request(confirmed=False)
            failed.log("actor_window_rejected", http_status=400)
            failed.log("attempt_failure", reason="context_window_rejected")
            infra = Attempt(folder, "attempt-transport")
            infra.begin("1")
            infra.log("attempt_failure", reason="confirmed_infrastructure_error")

            stats = write_stage_report(folder.parent, ["42", "43"])
            self.assertEqual(stats["expected_chains"], 2)
            self.assertEqual(stats["accepted_audited_chains"], 1)
            self.assertEqual(stats["scored_chains"], 1)
            self.assertEqual(stats["chains_with_cross_subtask_exposure"], 1)
            self.assertEqual(stats["other_actor_attempts_with_infrastructure_error"], 1)
            self.assertEqual(stats["other_actor_attempts_with_failure"], 2)
            self.assertEqual(stats["accepted_audited_counts"]["generated"], 2)
            self.assertEqual(
                stats["other_actor_attempts_observed_counts"][
                    "sources_only_in_unconfirmed_requests"
                ],
                1,
            )
            self.assertFalse((folder.parent / "43").exists())
            runs = json.loads((folder / "webshop-exposure.json").read_bytes())[
                "attempts"
            ]
            self.assertEqual(runs["attempt-rescore"]["role"], "scoring_only")
            accepted = runs[actor.path.name]
            self.assertEqual(
                [(s["id"], s["verdict"]) for s in accepted["sources"]],
                [("1:2", "Success"), ("2:2", "False")],
            )
            self.assertEqual(accepted["counts"]["sources_never_in_later_request"], 1)
            self.assertEqual(accepted["counts"]["sources_confirmed_same_subtask"], 1)
            self.assertEqual(accepted["counts"]["sources_confirmed_cross_subtask"], 1)
            reqs = accepted["requests"]
            self.assertEqual([r["status"] for r in reqs], ["confirmed"] * 3)
            self.assertEqual(reqs[0]["transport_retries"], 1)
            self.assertEqual(reqs[0]["same_subtask_sources"], ["1:2"])
            self.assertEqual(reqs[1]["earlier_subtask_sources"], ["1:2"])
            self.assertEqual(
                runs[failed.path.name]["requests"][0]["status"], "window_rejected"
            )

    def test_payload_mismatch_or_damaged_trace_does_not_imply_exposure(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "42"
            actor = Attempt(folder, "attempt-first")
            actor.begin("1")
            actor.buy_and_observe(SUCCESS)
            actor.request(
                altered=f"[Examples]\n{SUCCESS}\n[Execution]\nTask:choose\nAction:"
            )
            actor.end()
            save_actor(folder, actor, ["1"])
            report = audit_chain(folder)
            self.assertFalse(report["accepted_audited"])
            attempt = report["attempts"][actor.path.name]
            self.assertEqual(attempt["counts"]["generated"], 1)
            self.assertEqual(attempt["counts"]["sources_confirmed"], 0)
            self.assertTrue(attempt["errors"])
            with (actor.path / "trace.jsonl.gz").open("wb") as f:
                f.write(b"invalid gzip")
            stats = write_stage_report(folder.parent, ["42"])
            self.assertEqual(stats["accepted_chains"], 1)
            self.assertEqual(stats["accepted_audited_chains"], 0)

    def test_unpaired_or_invalid_response_cannot_establish_model_receipt(self):
        with TemporaryDirectory() as root:
            folder = Path(root) / "42"
            for name, with_response in (
                ("attempt-lost", False),
                ("attempt-mismatch", True),
            ):
                actor = Attempt(folder, name)
                actor.begin("1")
                actor.buy_and_observe(FALSE)
                actor.request(confirmed=False)
                if with_response:
                    actor.log(
                        "actor_response",
                        response={
                            "usage": {"prompt_tokens": 1},
                            "prompt_token_ids": [11],
                            "choices": [{"message": {"content": "Finish"}}],
                        },
                    )
            for name, attempt in audit_chain(folder)["attempts"].items():
                self.assertEqual(attempt["counts"]["sources_confirmed"], 0)
                self.assertEqual(
                    attempt["counts"]["sources_only_in_unconfirmed_requests"], 1
                )
                self.assertEqual(
                    attempt["requests"][0]["status"],
                    "invalid_response"
                    if name.endswith("mismatch")
                    else "no_verified_response",
                )


if __name__ == "__main__":
    unittest.main()
