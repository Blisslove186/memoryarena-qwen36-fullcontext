import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from full_context.actor_client import Context, ProtocolError
from full_context.runner import PROTOCOL_VERSION, SHOPPING_PROTOCOL, check_output_protocol
from full_context.traces import atomic
from full_context.verification import verify_stage


def messages(prior=(), actions=""):
    history = ""
    if prior:
        history = (
            "[Current Purchases so far (shopping traces for early bought products of current attempt)]\n"
            + "\n".join(row.strip() for row in prior)
            + "\n[End of Current Purchases]\n"
        )
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {
            "role": "user",
            "content": "[Role]\nreference\n[Execution]\nTask:"
            + history
            + "The current task:\nChoose one product\n"
            + actions
            + "Action:",
        },
    ]


class WebShopProtocolTests(unittest.TestCase):
    def test_send_mage_request_and_verify_cross_subtask_history(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            chain = out / "smoke" / "shopping" / "9"
            directory = chain / "attempt-test"
            ctx = Context(directory, ["1", "2"], 60)
            posts = []
            tokens = [1, 2]

            def post(url, payload):
                posts.append((url, payload))
                if url.endswith("/tokenize"):
                    return {"count": 2, "tokens": tokens, "max_model_len": 131072}
                return {
                    "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
                    "prompt_token_ids": tokens,
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": " click ",
                                "reasoning": "hidden",
                            }
                        }
                    ],
                }

            ctx._post = post
            first_trace = "Choose one product\nAction:click\nObservation: page\n"
            ctx.begin("1")
            self.assertEqual(ctx.ask_mage(messages(), []), "click")
            ctx.end("1", {}, mage_shopping_trace=first_trace)
            ctx.begin("2")
            with self.assertRaisesRegex(ProtocolError, "previous subtask"):
                ctx.ask_mage(messages(), [first_trace])
            ctx.ask_mage(messages([first_trace]), [first_trace])
            ctx.end("2", {}, mage_shopping_trace="second subtask\n")
            for _, body in posts[1::2]:
                self.assertEqual(body["max_completion_tokens"], 65536)
                self.assertEqual(
                    body["chat_template_kwargs"], {"enable_thinking": True}
                )
                self.assertFalse(
                    body.keys()
                    & {"max_tokens", "temperature", "top_p", "seed", "tools", "stop"}
                )
            with gzip.open(
                directory / "trace.jsonl.gz", "rt", encoding="utf-8"
            ) as stream:
                requests = [
                    row
                    for line in stream
                    if (row := json.loads(line))["kind"] == "actor_request"
                ]
            self.assertEqual(
                requests[1]["mage_webshop_history"]["previous_traces"], [first_trace]
            )
            atomic(chain / "submissions.json", {"actor_attempt": directory.name})
            verify_stage({"domains": {"shopping": {"smoke": ["9"]}}}, "smoke", out)
            gate = json.loads((out / "smoke" / "history-gate.json").read_bytes())
            self.assertEqual(gate["shopping"]["cross_subtask_requests"], 1)

    def test_legacy_outputs_are_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            check_output_protocol(root, require_existing=False, manifest_sha256="current")
            (root / "formal").mkdir()
            with self.assertRaisesRegex(RuntimeError, "missing versioned"):
                check_output_protocol(root, require_existing=False, manifest_sha256="current")
            atomic(root / "protocol.json", {"shopping_protocol": "old"})
            with self.assertRaisesRegex(RuntimeError, "different experiment"):
                check_output_protocol(root, require_existing=True, manifest_sha256="current")
            for previous in (
                "mage-full-context-reference-v1",
                "mage-full-context-reference-v2",
                "mage-full-context-reference-v3",
                "mage-full-context-reference-v4",
            ):
                with self.subTest(previous=previous):
                    atomic(root / "protocol.json", {
                        "version": previous,
                        "shopping_protocol": SHOPPING_PROTOCOL, "manifest_sha256": "current",
                    })
                    with self.assertRaisesRegex(RuntimeError, "different experiment"):
                        check_output_protocol(root, require_existing=True, manifest_sha256="current")
            atomic(root / "protocol.json", {
                "version": PROTOCOL_VERSION, "shopping_protocol": SHOPPING_PROTOCOL,
                "manifest_sha256": "current",
            })
            check_output_protocol(root, require_existing=True, manifest_sha256="current")
            with self.assertRaisesRegex(RuntimeError, "different frozen manifest"):
                check_output_protocol(root, require_existing=True, manifest_sha256="other")


if __name__ == "__main__":
    unittest.main()
