"""Pinned sequential reasoning tasks from MemoryArena/run_math.py and its MathAgent."""

import importlib.util
import json
import os
from functools import lru_cache
from pathlib import Path
import re
import sys

KINDS = {
    "math": ("formal_reasoning_math", "math", 40),
    "physics": ("formal_reasoning_phys", "phys", 20),
}


@lru_cache(maxsize=None)
def load_rows(dataset, expected):
    path = Path(os.environ["MEMORYARENA_TASKS_DIR"]) / dataset / "data.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows = {str(row["id"]): row for row in records}
    if len(rows) != len(records) or len(rows) != expected:
        raise ValueError(f"Invalid {dataset} catalog count: {len(rows)}/{expected}")
    for row in rows.values():
        n = len(row["questions"])
        if (
            not n
            or len(row["answers"]) != n
            or ("backgrounds" in row and len(row["backgrounds"]) != n)
        ):
            raise ValueError(f"Misaligned tasks in {dataset}, id={row['id']}")
    return rows


def catalog(kind):
    dataset, _, n = KINDS[kind]
    return {
        i: [str(j) for j in range(len(r["questions"]))]
        for i, r in load_rows(dataset, n).items()
    }


def row_for(kind, chain_id):
    dataset, _, n = KINDS[kind]
    return load_rows(dataset, n)[chain_id]


def run(ctx, chain_id, kind):
    from .upstream_components import reasoning_protocol

    system, tools, helper_messages = reasoning_protocol()
    from agent.math import MathAgent

    row = row_for(kind, chain_id)
    ctx.messages.append({"role": "system", "content": system})
    for j, (question, background) in enumerate(
        zip(row["questions"], row["backgrounds"], strict=True)
    ):
        sub = str(j)
        ctx.begin(sub)
        prompt = MathAgent.build_prompt(None, task=question, background=background)
        ctx.messages.append({"role": "user", "content": prompt})
        answer, reason = "", "step_limit"
        for _ in range(30):
            msg = ctx.ask(ctx.messages, tools=tools)
            ctx.messages.append(msg)
            calls = msg.get("tool_calls") or []
            if not calls:
                answer, reason = (msg.get("content") or "").strip(), "final"
                if not answer and ctx.last_finish_reason == "length":
                    reason = "length"
                break
            for call in calls:
                fn = call["function"]
                try:
                    args = json.loads(fn["arguments"])
                    query = args["input"]
                    if (
                        fn["name"] != "reasoning"
                        or not isinstance(query, str)
                        or not query.strip()
                    ):
                        raise ValueError("Expected a reasoning call with string input")
                except (KeyError, TypeError, ValueError) as err:
                    result = f"Invalid tool call: {err}"
                else:
                    # Official MathAgent.reasoning is itself a nested model call. It
                    # receives the tool argument, while the outer actor retains the
                    # entire chain and the visible result of every tool call.
                    ctx.event("reasoning_tool_request", tool_call_id=call["id"])
                    result = (
                        ctx.tool_completion(helper_messages(query)).get("content")
                        or "No content was provided."
                    )
                ctx.event(
                    "reasoning_tool_observation",
                    subtask=sub,
                    call_id=call["id"],
                    tool=fn["name"],
                    observation=result,
                )
                ctx.messages.append(
                    {
                        "role": "tool",
                        "name": fn["name"],
                        "tool_call_id": call["id"],
                        "content": result,
                    }
                )
        ctx.end(sub, answer, stop_reason=reason)


@lru_cache(maxsize=2)
def judge_module(kind):
    root = Path(os.environ.get("MAGE_ROOT", "/workspace/MAGE"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    package = KINDS[kind][1]
    path = root / "benchmark" / package / f"{package}_env.py"
    spec = importlib.util.spec_from_file_location(f"fc_mage_{package}_judge", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_verdict(raw):
    lines = [
        s.strip().replace("**", "").replace("__", "")
        for s in (raw or "").splitlines()
        if s.strip()
    ]
    if not lines:
        return None
    # The rubric asks for a verdict followed by an explanation. It is fine for
    # the explanation to say that another solution would have been incorrect.
    label = r"(?:verdict\s*:\s*)?(incorrect|correct)\b"
    match = re.match(label, lines[0], re.I)
    if not match:
        return None
    value = match.group(1).lower()
    tail = lines[0][match.end() :]
    if re.match(
        r"^[\s,.;:\[(—–-]*(?:[/|]|and\b|or\b)\s*\*?(?:in)?correct\b", tail, re.I
    ):
        return None
    for line in lines[1:]:
        other = re.fullmatch(label + r"[.!]?", line, re.I)
        if other and other.group(1).lower() != value:
            return None
    return int(value == "correct")


def score(ctx, chain_id, submissions, kind):
    row, module = row_for(kind, chain_id), judge_module(kind)
    outcomes = {}
    backgrounds = []
    env = module.MathEnvironment if kind == "math" else module.PhysEnvironment
    for j, (q, ref, bg) in enumerate(
        zip(row["questions"], row["answers"], row["backgrounds"], strict=True)
    ):
        sub = str(j)
        cleaned = env._strip_latex_preamble(bg)
        if cleaned and cleaned not in backgrounds:
            backgrounds.append(cleaned)
        if sub in ctx.forced_zero:
            outcomes[sub] = 0
            continue
        if sub not in submissions:
            outcomes[sub] = None
            continue
        answer = submissions[sub]
        if not answer:
            outcomes[sub] = 0
            continue
        prompt = module.JUDGE_USER_TEMPLATE.format(
            question=q,
            reference=ref,
            predicted=answer,
            background="\n\n".join(backgrounds),
        )
        raw = ctx.judge(
            [
                {"role": "system", "content": module.JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            subtask=sub,
        )
        value = parse_verdict(raw)
        outcomes[sub] = value
        ctx.event(
            "offline_judge_verdict",
            domain=kind,
            subtask=sub,
            raw=raw,
            parsed=value,
            parse_status="ok" if value is not None else "unscored",
            fallback=False,
        )
    return {
        "outcomes": outcomes,
        "scorer": f"mage-{kind}-rubric/qwen3.6-27b-strict-verdict",
    }
