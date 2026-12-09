"""Check actual generation requests during engineering stages, independently of reward."""

import gzip
import json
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
            with gzip.open(path, "rt", encoding="utf8") as stream:
                for line in stream:
                    e = json.loads(line)
                    if e["kind"] == "actor_request":
                        body = e["payload"]
                        messages = body["messages"]
                        if (
                            messages[: len(previous)] != previous
                            or set(body) & {"temperature", "top_k", "top_p", "seed"}
                            or pending is not None
                        ):
                            raise RuntimeError(f"invalid visible input in {path}")
                        if previous and previous_sub != e["active_subtask"]:
                            crossed += 1
                        pending = e["input_tokens"]
                        if body["max_tokens"] != min(65536, 131072 - pending):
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
