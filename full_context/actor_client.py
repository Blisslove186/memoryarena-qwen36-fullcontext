"""Chat-completions client based on MAGE LLMBackend, taking structured history."""

import copy
import json
import os
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from .manifest import MODEL
from .traces import event


class WindowExhausted(Exception):
    pass


class ProtocolError(RuntimeError):
    pass


def assert_react_prompt(prompt, history, current_trace):
    _, execution, body = prompt.partition("\n[Execution]\nTask:")
    if not execution or not body.startswith(history) or not body.endswith(current_trace + "Action:"):
        raise ProtocolError("MAGE ReAct prompt lost part of the visible history")


def assert_mage_webshop_prompt(messages, prior_traces, action_chain_text):
    """Check the actual MAGE message layout and untruncated history."""
    if (
        len(messages) != 2
        or messages[0] != {"role": "system", "content": "You are a helpful assistant."}
        or set(messages[1]) != {"role", "content"}
        or messages[1]["role"] != "user"
    ):
        raise ProtocolError("MAGE WebShop expects exactly two text messages")
    prompt = messages[1]["content"]
    _, execution, task_history = prompt.partition("\n[Execution]\nTask:")
    if not execution or not task_history.endswith(action_chain_text + "Action:"):
        raise ProtocolError("MAGE WebShop prompt dropped the current action chain")
    if prior_traces:
        start = "[Current Purchases so far (shopping traces for early bought products of current attempt)]\n"
        end = "\n[End of Current Purchases]\n"
        prior = "\n".join(trace.strip() for trace in prior_traces)
        if not task_history.startswith(start + prior + end):
            raise ProtocolError("MAGE WebShop prompt dropped a previous subtask trace")


class Context:
    def __init__(self, directory, expected, step_limit):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.root = Path(os.getenv("MEMORYARENA_ROOT", "/workspace/MemoryArena"))
        self.expected = expected
        self.step_limit = step_limit
        self.messages = []
        self.submissions = {}
        self.forced_zero = set()
        self.previous = []
        self.active = None
        self.steps = 0
        self.last_finish_reason = None
        self.last_judge_unavailable = False
        self.totals = {"actor": 0, "judge": 0}
        self.base = os.getenv("ACTOR_BASE_URL", "http://127.0.0.1:8004/v1").rstrip("/")
        self.http = build_opener(ProxyHandler({}))

    def event(self, kind, **fields):
        fields = {"active_subtask": self.active, "step": self.steps, **fields}
        event(self.directory, kind, **fields)
        if kind in {
            "begin",
            "end",
            "mage_action",
            "skipped_window",
            "travel_tool",
            "shopping_step",
            "search_tool_observation",
            "reasoning_tool_observation",
        }:
            event(
                self.directory,
                kind,
                filename="step-evidence.jsonl.gz",
                **fields,
            )

    def begin(self, sub_id):
        sub_id = str(sub_id)
        if self.active is not None or self.expected[len(self.submissions)] != sub_id:
            raise ProtocolError(f"unexpected subtask {sub_id}")
        self.active, self.steps, self.last_finish_reason = sub_id, 0, None
        self.event("begin", sub_id=sub_id)

    def end(self, sub_id, submission, **extra):
        sub_id = str(sub_id)
        if self.active != sub_id:
            raise ProtocolError(f"unexpected submission {sub_id}")
        self.event("end", sub_id=sub_id, submission=submission, **extra)
        self.submissions[sub_id] = submission
        self.active = None

    def _post(self, url, body):
        req = Request(
            url,
            json.dumps(body, ensure_ascii=False).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self.http.open(req, timeout=3600) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                detail = error.read().decode("utf-8", errors="replace")
            self.event("local_request_error", url=url, status=error.code, detail=detail)
            raise
        except (OSError, json.JSONDecodeError) as error:
            self.event("local_request_error", url=url, detail=str(error))
            raise

    def ask(self, messages, tools=None):
        if self.active is None or self.steps >= self.step_limit:
            raise ProtocolError(
                "actor called outside a subtask or after its step budget"
            )
        if messages[: len(self.previous)] != self.previous:
            raise ProtocolError(
                "visible actor history changed or its prefix was dropped"
            )
        for m in messages:
            if set(m) & {"reasoning", "reasoning_content", "verdict", "reward"}:
                raise ProtocolError("diagnostic field in actor history")
        self.steps += 1
        visible = self._completion(messages, tools, judge=False)
        self.previous = copy.deepcopy(messages)
        # Some protocols replay a parsed action, others the entire assistant turn;
        # the adapters append what their protocol actually showed.
        return visible

    def ask_mage(self, messages, previous_purchase_traces, *, action_chain_text=""):
        """Generate one action from the reference WebShop BaseAgent prompt."""
        if self.active is None or self.steps >= self.step_limit:
            raise ProtocolError(
                "actor called outside a subtask or after its step budget"
            )
        past = list(previous_purchase_traces)
        assert_mage_webshop_prompt(messages, past, action_chain_text)
        self.steps += 1
        visible = self._completion(
            messages,
            None,
            judge=False,
            mage_history={
                "previous_traces": past,
                "current_action_chain": action_chain_text,
            },
        )
        return (visible.get("content") or "").strip()

    def ask_react(self, prompt, history, current_trace, *, thinking):
        if self.active is None or self.steps >= self.step_limit:
            raise ProtocolError("MAGE action requested outside the subtask budget")
        assert_react_prompt(prompt, history, current_trace)
        self.steps += 1
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt},
        ]
        visible = self._completion(
            messages, None, judge=False, thinking=thinking,
            mage_history={"previous": history, "current_action_chain": current_trace},
        )
        return (visible.get("content") or "").strip()

    def judge(self, messages, *, subtask=None):
        self.last_judge_unavailable = False
        try:
            msg = self._completion(messages, None, judge=True, subtask=subtask)
        except (OSError, json.JSONDecodeError, ProtocolError) as error:
            self.last_judge_unavailable = True
            # The score adapters interpret an empty verdict as missing. Keep
            # scoring the other subtasks in this chain against the same submissions.
            self.event(
                "judge_unavailable",
                active_subtask=subtask,
                error_type=type(error).__name__,
                detail=str(error),
            )
            return ""
        return msg.get("content") or ""

    def tool_completion(self, messages):
        return self._completion(messages, None, judge=False, nested=True)

    def _completion(
        self, messages, tools, judge, nested=False, subtask=None, mage_history=None,
        thinking=True,
    ):
        args = {
            "model": MODEL,
            "messages": messages,
            "chat_template_kwargs": {
                "enable_thinking": thinking,
                "preserve_thinking": False,
            },
        }
        if mage_history is not None:
            del args["chat_template_kwargs"]["preserve_thinking"]
        if tools:
            args["tools"] = tools
        kind = "judge" if judge else ("tool_model" if nested else "actor")
        target = subtask if judge else self.active
        tok = self._post(self.base.removesuffix("/v1") + "/tokenize", args)
        count = int(tok["count"])
        if tok["max_model_len"] != 131072 or len(tok["tokens"]) != count:
            raise ProtocolError("server tokenizer/window differs from frozen protocol")
        budget = min(65536, 131072 - count)
        if budget < 1:
            self.event(
                kind + "_overflow",
                active_subtask=target,
                input_tokens=count,
                messages=messages,
                tools=tools,
            )
            if judge:
                raise ProtocolError("judge context exhausted; judgement unavailable")
            raise WindowExhausted()
        budget_field = (
            "max_completion_tokens" if mage_history is not None else "max_tokens"
        )
        body = {**args, budget_field: budget, "return_token_ids": True}
        if judge:
            body.update(temperature=0, top_p=1, seed=2026)
        evidence = {}
        if mage_history is not None:
            field = "mage_react_history" if "previous" in mage_history else "mage_webshop_history"
            evidence[field] = mage_history
        self.event(
            kind + "_request",
            active_subtask=target,
            input_tokens=count,
            payload=body,
            **evidence,
        )
        answer = self._post(self.base + "/chat/completions", body)
        self.event(kind + "_response", active_subtask=target, response=answer)
        if answer.get("usage", {}).get("prompt_tokens") != count or tok[
            "tokens"
        ] != answer.get("prompt_token_ids"):
            raise ProtocolError(
                "actual generation prompt tokens disagree with server template preflight"
            )
        self.totals["judge" if judge else "actor"] += int(
            answer["usage"]["total_tokens"]
        )
        msg = answer["choices"][0]["message"]
        visible = {
            k: copy.deepcopy(msg[k])
            for k in ("role", "content", "tool_calls")
            if msg.get(k) is not None
        }
        if mage_history is not None:
            if not (msg.get("reasoning_content") or msg.get("reasoning")):
                from agentcore.llm.LLMBackend import VLLMLLM

                _, visible["content"] = VLLMLLM._extract_think_block(
                    (visible.get("content") or "").strip()
                )
        elif "<think>" in (msg.get("content") or "") or "</think>" in (
            msg.get("content") or ""
        ):
            raise ProtocolError("unparsed thinking tags in visible output")
        if not visible.get("content") and "tool_calls" not in visible:
            visible["content"] = ""
        if kind == "actor":
            self.last_finish_reason = answer["choices"][0].get("finish_reason")
            event(
                self.directory,
                "decision",
                filename="step-evidence.jsonl.gz",
                active_subtask=self.active,
                step=self.steps,
                added_messages=[]
                if mage_history is not None
                else messages[len(self.previous) :],
                visible_response=visible,
                input_tokens=count,
                generation_budget=budget,
                finish_reason=self.last_finish_reason,
            )
        return visible
