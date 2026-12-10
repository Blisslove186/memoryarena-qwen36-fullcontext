"""Check actual generation requests during engineering stages, independently of reward."""

import gzip
import json
from .actor_client import assert_mage_webshop_prompt
from .traces import atomic


def verify_stage(manifest, stage, out):
    summary = {}
    for name, de in manifest["domains"].items():
        crossed = rendered = 0
        for tid in de[stage]:
            chain = out / stage / name / tid
            saved = json.loads((chain / "submissions.json").read_bytes())
            path = chain / saved["actor_attempt"] / "trace.jsonl.gz"
            previous, previous_sub, pending = [], None, None
            shopping_traces, current_shopping_history = [], ""
            with gzip.open(path, "rt", encoding="utf8") as stream:
                for line in stream:
                    e = json.loads(line)
                    if name == "shopping" and e["kind"] == "end":
                        shopping_traces.append(e["mage_shopping_trace"])
                    if e["kind"] == "actor_request":
                        body = e["payload"]
                        messages = body["messages"]
                        if (
                            set(body) & {"temperature", "top_k", "top_p", "seed"}
                            or pending is not None
                        ):
                            raise RuntimeError(f"invalid visible input in {path}")
                        budget_field = "max_tokens"
                        if name == "shopping":
                            budget_field = "max_completion_tokens"
                            history = e["mage_webshop_history"]
                            if history["previous_traces"] != shopping_traces:
                                raise RuntimeError(
                                    f"WebShop did not carry prior subtask traces in {path}"
                                )
                            action_chain = history["current_action_chain"]
                            if previous_sub != e["active_subtask"]:
                                current_shopping_history = ""
                            if not action_chain.startswith(current_shopping_history):
                                raise RuntimeError(
                                    f"WebShop current subtask history changed in {path}"
                                )
                            current_shopping_history = action_chain
                            assert_mage_webshop_prompt(
                                messages, shopping_traces, action_chain
                            )
                            if (
                                body["chat_template_kwargs"]
                                != {"enable_thinking": True}
                                or "tools" in body
                            ):
                                raise RuntimeError(
                                    f"invalid WebShop generation input in {path}"
                                )
                        elif messages[: len(previous)] != previous:
                            raise RuntimeError(
                                f"visible input dropped its prefix in {path}"
                            )
                        if previous and previous_sub != e["active_subtask"]:
                            crossed += 1
                        pending = e["input_tokens"]
                        if body[budget_field] != min(65536, 131072 - pending):
                            raise RuntimeError("wrong completion budget")
                        previous, previous_sub = messages, e["active_subtask"]
                    if e["kind"] == "actor_response":
                        resp = e["response"]
                        if pending != len(resp["prompt_token_ids"]):
                            raise RuntimeError("render/generation token count mismatch")
                        pending = None
                        rendered += 1
                if pending is not None:
                    raise RuntimeError("incomplete actor turn")
        if crossed == 0:
            raise RuntimeError(f"{stage}/{name}: no verified cross-subtask request")
        summary[name] = {
            "verified_rendered_requests": rendered,
            "cross_subtask_requests": crossed,
        }
    atomic(out / stage / "history-gate.json", summary)
