"""MAGE math/physics actions and rubrics, with an append-only ReAct history."""

import json
import os
import socket

from ..manifest import MODEL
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


class _JudgeBackend:
    """Use the logged transport for the pinned environment's judge_answer method."""

    temperature, top_p, seed, enable_thinking = 0, 1, 2026, True

    def __init__(self, ctx):
        self.ctx = ctx
        self.llm_name = MODEL
        self.base_url = ctx.base

    def begin(self, sid):
        self.sid = sid
        self.called = False
        self.unavailable = False
        self.raw = None
        self.transport_exception = None

    def run(self, prompt, system_prompt):
        self.called = True
        try:
            self.raw = self.ctx.judge(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                subtask=self.sid,
            )
        except Exception as exc:
            # An unexpected client/trace failure must remain retryable. The
            # pinned environment catches Exception, so propagate after it returns.
            self.transport_exception = exc
            raise
        if self.ctx.last_judge_unavailable:
            self.unavailable = True
            raise ConnectionError(
                "judge transport unavailable; see judge_unavailable trace"
            )
        if not isinstance(self.raw, str):
            self.transport_exception = TypeError("Judge returned non-text response")
            raise self.transport_exception
        return self.raw


def score(ctx, chain_id, submissions, kind):
    row = reasoning.row_for(kind, chain_id)
    module = reasoning.judge_module(kind)
    env_class = module.MathEnvironment if kind == "math" else module.PhysEnvironment
    backend = _JudgeBackend(ctx)
    env = env_class(judge_llm=backend)
    backgrounds, outcomes, status, pairs = [], {}, {}, {}
    for index, (question, gold, bg) in enumerate(
        zip(row["questions"], row["answers"], row["backgrounds"], strict=True)
    ):
        sid = str(index)
        prediction = submissions.get(sid)
        pairs[sid] = [gold, prediction]
        cleaned = env._strip_latex_preamble(bg)
        if cleaned and cleaned not in backgrounds:
            backgrounds.append(cleaned)
        if prediction is None:
            outcomes[sid], status[sid] = None, "missing_submission"
            continue
        # The released evaluator calls the judge even on an empty prediction
        # after an attempted subtask.
        backend.begin(sid)
        correct, explanation = env.judge_answer(
            question=question,
            background="\n\n".join(backgrounds),
            predicted=prediction,
            reference=gold,
        )
        if backend.transport_exception is not None:
            raise backend.transport_exception
        outcomes[sid] = int(correct)
        if backend.unavailable:
            status[sid] = "judge_unavailable_string_fallback"
        elif backend.called:
            status[sid] = "judge_response"
        else:
            status[sid] = "judge_cache_hit"
        ctx.event(
            "offline_judge_verdict",
            domain=kind,
            subtask=sid,
            raw=backend.raw,
            parsed=outcomes[sid],
            explanation=explanation,
            status=status[sid],
            fallback=backend.unavailable,
        )
    return {
        "scorer": f"MAGE {env_class.__name__}.judge_answer / {MODEL}",
        "outcomes": outcomes,
        "judge_status": status,
        "answer_pairs": pairs,
    }
