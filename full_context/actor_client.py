"""Chat-completions client based on MAGE LLMBackend, taking structured history."""

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from .failures import retryable_infrastructure
from .manifest import MODEL
from .traces import event


class WindowExhausted(Exception):
    pass


class ProtocolError(RuntimeError):
    pass


class RequestWindowRejected(ProtocolError):
    """The vLLM server rejected the submitted prompt and completion allowance."""


class _RequestFailure(Exception):
    """Expose only the typed retry decision to the upstream substring matcher."""


def assert_react_prompt(prompt, history, current_trace):
    _, execution, body = prompt.partition("\n[Execution]\nTask:")
    if (
        not execution
        or not body.startswith(history)
        or not body.endswith(current_trace + "Action:")
    ):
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
        self.actor_usage = {
            "num_calls": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_tokens": 0,
        }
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
            with self.http.open(req, timeout=1200) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                detail = error.read().decode("utf-8", errors="replace")
            error.response_body = detail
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
            messages,
            None,
            judge=False,
            thinking=thinking,
            mage_history={"previous": history, "current_action_chain": current_trace},
        )
        return (visible.get("content") or "").strip()

    def judge(self, messages, *, subtask=None):
        self.last_judge_unavailable = False
        try:
            msg = self._completion(messages, None, judge=True, subtask=subtask)
        except Exception as error:
            if not retryable_infrastructure(error):
                raise
            self.last_judge_unavailable = True
            # Formal-domain adapters pass transport failures to the upstream
            # judge so its published fallback handles the original submission.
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

    def _tokenize(self, body):
        args = {
            key: body[key]
            for key in ("model", "messages", "chat_template_kwargs", "tools")
            if key in body
        }
        tok = self._post(self.base.removesuffix("/v1") + "/tokenize", args)
        if tok["max_model_len"] != 131072 or len(tok["tokens"]) != int(tok["count"]):
            raise ProtocolError("server tokenizer/window differs from frozen protocol")
        return tok

    def _request_event(self, kind, target, body, tok, history=None):
        evidence = {}
        if history is not None:
            field = (
                "mage_react_history"
                if "previous" in history
                else "mage_webshop_history"
            )
            evidence[field] = history
        self.event(
            kind + "_request",
            active_subtask=target,
            input_tokens=tok["count"],
            payload=body,
            **evidence,
        )

    def _send_checked(self, kind, target, body, tok):
        try:
            answer = self._post(self.base + "/chat/completions", body)
        except HTTPError as error:
            detail = getattr(error, "response_body", "")
            allowance = body.get("max_completion_tokens", 0)
            if (
                error.code == 400
                and tok["count"] + allowance > 131072
                and "context length" in detail.lower()
            ):
                self.event(
                    kind + "_window_rejected",
                    active_subtask=target,
                    input_tokens=tok["count"],
                    requested_output=allowance,
                    http_status=error.code,
                    response_body=detail,
                )
                raise RequestWindowRejected(
                    f"vLLM rejected {tok['count']} input + {allowance} requested output tokens for its 131072-token window"
                ) from error
            # Retain the original diagnostic for the trace and chain status.
            # Only the typed failure classification controls automatic retries.
            if detail:
                error.msg = f"{error.reason}: {detail}"
            raise
        self.event(kind + "_response", active_subtask=target, response=answer)
        if answer.get("usage", {}).get("prompt_tokens") != tok["count"] or tok[
            "tokens"
        ] != answer.get("prompt_token_ids"):
            raise ProtocolError(
                "actual generation prompt tokens disagree with server template preflight"
            )
        return answer

    def _mage_completion(self, messages, *, kind, target, history, thinking):
        from agentcore.llm.LLMBackend import BaseLLM, VLLMLLM
        from agentcore.llm.LLMConfig import LLMConfig

        # Every published MAGE call takes one user prompt and an optional
        # system prompt. Let VLLMLLM.run construct its normal request.
        roles = [message["role"] for message in messages]
        if roles not in (["user"], ["system", "user"]):
            raise ProtocolError(
                "MAGE expects one user prompt and an optional system prompt"
            )
        system = messages[0]["content"] if len(messages) == 2 else None
        config = {"llm_name": MODEL, "base_url": self.base, "enable_thinking": thinking}
        if kind == "judge":
            config.update(temperature=0, top_p=1, seed=2026)

        body = tok = answer = None
        attempts = 0

        def send(**kwargs):
            nonlocal body, tok, answer, attempts
            # Flatten the SDK extra_body at the wire boundary. The only
            # additional generation field asks vLLM to return prompt token IDs.
            extra = kwargs.pop("extra_body", {})
            payload = {**kwargs, **extra, "return_token_ids": True}
            if body is None:
                tok = self._tokenize(payload)
                body = payload
                self._request_event(kind, target, body, tok, history)
            elif payload != body:
                raise ProtocolError("MAGE changed the payload during a transport retry")
            else:
                self.event(
                    kind + "_transport_retry",
                    active_subtask=target,
                    failed_attempt=attempts,
                )
            attempts += 1
            answer = self._send_checked(kind, target, body, tok)
            msg = {"content": None, **answer["choices"][0]["message"]}
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(**msg))],
                usage=SimpleNamespace(**answer["usage"]),
            )

        def create(**kwargs):
            try:
                return send(**kwargs)
            except Exception as error:
                # The pinned backend retries on words such as "connection" or
                # "503". Raw server bodies may echo model input and cannot
                # establish that a request should be repeated.
                message = ("temporary service connection failure"
                           if retryable_infrastructure(error) else "request failed")
                raise _RequestFailure(message) from error

        class TracedVLLM(VLLMLLM):
            def __init__(self):
                # Inject our observed chat transport instead of allocating a
                # second HTTP client. Inherit the whole upstream run method.
                BaseLLM.__init__(self, LLMConfig(config))
                self.client = SimpleNamespace(
                    chat=SimpleNamespace(completions=SimpleNamespace(create=create))
                )

        backend = TracedVLLM()
        try:
            content = backend.run(messages[-1]["content"], system_prompt=system)
        except _RequestFailure as failure:
            raise failure.__cause__ from None
        summary = backend.get_trace_summary()
        return {"role": "assistant", "content": content}, body, tok, answer, summary

    def _completion(
        self,
        messages,
        tools,
        judge,
        nested=False,
        subtask=None,
        mage_history=None,
        thinking=True,
    ):
        kind = "judge" if judge else ("tool_model" if nested else "actor")
        target = subtask if judge else self.active
        if mage_history is not None or judge:
            visible, body, tok, answer, summary = self._mage_completion(
                messages,
                kind=kind,
                target=target,
                history=mage_history,
                thinking=thinking,
            )
            count, budget = tok["count"], body["max_completion_tokens"]
        else:
            body = {
                "model": MODEL,
                "messages": messages,
                "chat_template_kwargs": {
                    "enable_thinking": thinking,
                    "preserve_thinking": False,
                },
            }
            if tools:
                body["tools"] = tools
            tok = self._tokenize(body)
            count = tok["count"]
            budget = min(65536, 131072 - count)
            if budget < 1:
                self.event(
                    kind + "_overflow",
                    active_subtask=target,
                    input_tokens=count,
                    messages=messages,
                    tools=tools,
                )
                raise WindowExhausted()
            body.update(max_tokens=budget, return_token_ids=True)
            self._request_event(kind, target, body, tok)
            answer = self._send_checked(kind, target, body, tok)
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
            usage = answer["usage"]
            summary = {
                "num_calls": 1,
                "total_prompt_tokens": usage["prompt_tokens"],
                "total_completion_tokens": usage["completion_tokens"],
                "total_tokens": usage["total_tokens"],
            }
        self.totals["judge" if judge else "actor"] += summary["total_tokens"]
        if not visible.get("content") and "tool_calls" not in visible:
            visible["content"] = ""
        if kind == "actor":
            for key in self.actor_usage:
                self.actor_usage[key] += summary[key]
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
