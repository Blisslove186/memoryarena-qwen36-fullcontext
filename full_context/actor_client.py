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
        self.totals = {"actor": 0, "judge": 0}
        self.base = os.getenv("ACTOR_BASE_URL", "http://127.0.0.1:8004/v1").rstrip("/")
        self.http = build_opener(ProxyHandler({}))

    def event(self, kind, **fields):
        fields = {"active_subtask": self.active, "step": self.steps, **fields}
        event(self.directory, kind, **fields)
        if kind in {
            "begin",
            "end",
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

    def judge(self, messages, *, subtask=None):
        try:
            msg = self._completion(messages, None, judge=True, subtask=subtask)
        except (OSError, json.JSONDecodeError, ProtocolError) as error:
            # The score adapters interpret an empty verdict as missing. Keep
            # scoring the other subtasks in this chain against the same submissions.
            self.event(
                "judge_unavailable", active_subtask=subtask,
                error_type=type(error).__name__, detail=str(error),
            )
            return ""
        return msg.get("content") or ""

    def tool_completion(self, messages):
        return self._completion(messages, None, judge=False, nested=True)

    def _completion(self, messages, tools, judge, nested=False, subtask=None):
        args = {
            "model": MODEL,
            "messages": messages,
            "chat_template_kwargs": {
                "enable_thinking": True,
                "preserve_thinking": False,
            },
        }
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
                kind + "_overflow", active_subtask=target,
                input_tokens=count, messages=messages, tools=tools,
            )
            if judge:
                raise ProtocolError("judge context exhausted; judgement unavailable")
            raise WindowExhausted()
        body = {**args, "max_tokens": budget, "return_token_ids": True}
        if judge:
            body.update(temperature=0, top_p=1, seed=2026)
        self.event(kind + "_request", active_subtask=target, input_tokens=count, payload=body)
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
        if "<think>" in (msg.get("content") or "") or "</think>" in (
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
                added_messages=messages[len(self.previous) :],
                visible_response=visible,
                input_tokens=count,
                generation_budget=budget,
                finish_reason=self.last_finish_reason,
            )
        return visible
