"""MAGE math/physics actions and rubrics, with an append-only ReAct history."""

import json
import os
import re
import socket

from . import reasoning
from .mage_react import baseline_examples, load_mage_module, run_subtask

catalog = reasoning.catalog


def _isolated_code_action(source):
    class IsolatedCodeExecutor(source.CodeExecutorAction):
        def __call__(self, code=""):
            # CodeExecutorAction itself runs inside the broker's disposable worker.
            path = os.environ.get("MAGE_CODE_SOCKET")
            if not path:
                raise RuntimeError("MAGE_CODE_SOCKET is required for CodeExecutor")
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.settimeout(185)
                sock.connect(path)
                sock.sendall((json.dumps({"code": code}) + "\n").encode("utf-8"))
                with sock.makefile("rb") as stream:
                    reply = json.loads(stream.readline())
            if "error" in reply or not isinstance(reply.get("output"), str):
                raise RuntimeError(
                    f"CodeExecutor infrastructure error: {reply.get('error', 'missing output')}"
                )
            return reply["output"]

    return IsolatedCodeExecutor()


def _prompts(source, domain):
    prefix = domain.upper() + "_MAGE_"
    role = getattr(source, prefix + "ROLE").replace(" with hierarchical memory", "")
    role = role.partition(", Store (")[0] + "."
    constraint = getattr(source, prefix + "CONSTRAINT").replace(
        ", Store, Backtrace", ""
    )
    constraint = constraint.replace(
        "Use Store to save intermediate results so that later sub-problems can reference them. ",
        "",
    )
    instruction = getattr(source, prefix + "INSTRUCTION")
    instruction = instruction.replace(
        "  4. Use Store to compress your derivation into a summary.\n", ""
    )
    instruction = instruction.replace("  5. Use Finish", "  4. Use Finish")
    instruction = instruction.replace(
        "  If stuck, use Backtrace to return to a previous step.\n", ""
    )
    return role, constraint, instruction


def run(ctx, chain_id, kind):
    domain = reasoning.KINDS[kind][1]
    source = load_mage_module(domain, domain + "_mage_agent")
    agent_class = source.MathMAGEAgent if kind == "math" else source.PhysMAGEAgent
    env_class = source.MathEnvironment if kind == "math" else source.PhysEnvironment
    role, constraint, agent_instruction = _prompts(source, domain)
    examples = baseline_examples(agent_class)
    row = reasoning.row_for(kind, chain_id)
    previous, backgrounds = [], []
    for index, (question, background) in enumerate(
        zip(row["questions"], row["backgrounds"], strict=True)
    ):
        sid = str(index)
        ctx.begin(sid)
        bg = env_class._strip_latex_preamble(background)
        if bg and bg not in backgrounds:
            backgrounds.append(bg)
        parts = []
        if backgrounds:
            parts.append(
                "=== BACKGROUND ===\n"
                + "\n\n".join(backgrounds)
                + "\n=== END BACKGROUND ==="
            )
        parts.append(
            f"=== PROBLEM (Sub-problem {index + 1}) ===\n"
            f"The current problem you need to solve:\n{question.strip()}\n=== END PROBLEM ==="
        )
        instruction = "\n\n".join(parts)
        answer, stop, trace = run_subtask(
            ctx,
            instruction=instruction,
            role=role,
            agent_instruction=agent_instruction,
            actions=[source.SymbolicReasoningAction(), _isolated_code_action(source)],
            previous=previous,
            max_steps=30,
            constraint=constraint,
            examples=examples,
        )
        fragment = f"{instruction}\n{trace}"
        ctx.end(sid, answer, stop_reason=stop, mage_react_trace=fragment)
        previous.append(fragment)


def _strict_verdict(raw):
    value = reasoning.parse_verdict(raw)
    if value is None:
        return None
    clean = raw.replace("**", "").replace("__", "")
    # Explicitly repeated verdict lines can carry their own explanations.
    # Words like "incorrect" in free-form supporting prose are not verdicts.
    labels = re.findall(
        r"^\s*(?:verdict\s*:\s*(correct|incorrect)\b|(correct|incorrect)\s*[:—–])",
        clean,
        re.I | re.M,
    )
    if any(int((a or b).lower() == "correct") != value for a, b in labels):
        return None
    return value


def score(ctx, chain_id, submissions, kind):
    row = reasoning.row_for(kind, chain_id)
    module = reasoning.judge_module(kind)
    env = module.MathEnvironment if kind == "math" else module.PhysEnvironment
    backgrounds, primary, reference = [], {}, {}
    for index, (question, gold, bg) in enumerate(
        zip(row["questions"], row["answers"], row["backgrounds"], strict=True)
    ):
        sid = str(index)
        cleaned = env._strip_latex_preamble(bg)
        if cleaned and cleaned not in backgrounds:
            backgrounds.append(cleaned)
        if sid in ctx.forced_zero:
            primary[sid] = reference[sid] = 0
            continue
        if sid not in submissions:
            primary[sid] = reference[sid] = None
            continue
        answer = submissions[sid]
        if not answer or not answer.strip():
            primary[sid] = reference[sid] = 0
            continue
        prompt = module.JUDGE_USER_TEMPLATE.format(
            question=question,
            reference=gold,
            predicted=answer,
            background="\n\n".join(backgrounds),
        )
        raw = ctx.judge(
            [
                {"role": "system", "content": module.JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            subtask=sid,
        )
        unavailable = getattr(ctx, "last_judge_unavailable", False)
        primary[sid] = None if unavailable else _strict_verdict(raw)
        if unavailable:
            reference[sid] = int(env._simple_verify(gold, answer))
        else:
            normalized = re.sub(r"[^\w\s]", "", raw or "").strip().upper()
            reference[sid] = int(
                "CORRECT" in normalized and "INCORRECT" not in normalized
            )
        ctx.event(
            "offline_judge_verdict",
            domain=kind,
            subtask=sid,
            raw=raw,
            parsed=primary[sid],
            mage_parsed=reference[sid],
            parse_status="ok" if primary[sid] is not None else "unscored",
            fallback=unavailable,
            fallback_scorer="mage-reference" if unavailable else None,
        )
    return {
        "scorer": f"mage-{kind}-rubric/qwen3.6-27b-strict-verdict",
        "outcomes": primary,
        "mage_outcomes": reference,
    }
