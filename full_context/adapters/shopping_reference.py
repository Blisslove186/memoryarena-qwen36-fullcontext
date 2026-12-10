"""Run the MAGE author's published WebShop Full Context loop with experiment logging."""

from functools import lru_cache
import math
import os
from pathlib import Path
import sys
from threading import Lock
from types import FunctionType, ModuleType, SimpleNamespace

from ..actions import ModelActionGuard
from .mage_webshop_source import reference_file, verify_reference
from .shopping import _rows, catalog

__all__ = ["catalog", "run", "score"]

_import_lock = Lock()


@lru_cache(maxsize=1)
def _reference():
    root = Path(os.environ.get("MAGE_ROOT", "/workspace/MAGE")).resolve()
    shop = root / "benchmark/webshop"
    for directory in (root, shop):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    import webshop_env

    if Path(webshop_env.__file__).resolve() != (shop / "webshop_env.py").resolve():
        raise RuntimeError(
            "The active webshop_env module is not from the pinned MAGE checkout"
        )
    path = reference_file()
    source = path.read_bytes()
    verify_reference(source)
    module = ModuleType("fc_author_shopping")
    module.__file__ = str(path)
    exec(compile(source, str(path), "exec"), module.__dict__)
    return module


def _run_reference(ctx, row, source, env, cap):
    """Use a per-chain namespace so concurrent bundles never share an environment."""
    count = len(row["questions"])
    subtasks = iter(str(i) for i in range(1, count + 1))

    class ObservedAgent(ModelActionGuard, source.FullContextShoppingAgent):
        def __init__(self, *args, session_idx, **kwargs):
            self.subtask = next(subtasks)
            self.session = session_idx
            ctx.begin(self.subtask)
            super().__init__(*args, session_idx=session_idx, **kwargs)
            self.logger.FLAG_PRINT = False

        def build_task(self, product_goal, previous_traces=None):
            self.goal = product_goal
            self.prior = list(previous_traces or [])
            self.task = super().build_task(product_goal, previous_traces)
            return self.task

        def llm_layer(self, prompt):
            chain = self.short_term_memory.get_action_chain(self.task)
            messages = [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ]
            return ctx.ask_mage(
                messages,
                self.prior,
                action_chain_text=source.action_chain_format(chain),
            ).strip()

        def forward(self, task, action):
            observation = super().forward(task, action)
            ctx.event(
                "shopping_step",
                session=self.session,
                action=action.name,
                parameters=action.params,
                valid=action.valid,
                input_status=self.action_input_status,
                observation=observation,
            )
            return observation

        def __call__(self, task):
            answer = super().__call__(task)
            chain = self.short_term_memory.get_action_chain(task)
            trace = self.goal + "\n" + source.action_chain_format(chain)
            state = env.sessions[self.session]
            submission = {
                "session": self.session,
                "session_asin": state.get("asin", ""),
                "session_reward": state.get("reward", 0.0),
                "final_answer": answer,
            }
            ctx.end(
                self.subtask,
                submission,
                mage_shopping_trace=trace,
                stop_reason="final" if task.completion == "completed" else "step_limit",
            )
            return answer

    # The posted snippet references finish_task without importing it. Its
    # inputs are the complete authoritative native results; audit them here,
    # then store the hard verdicts through the runner's offline score API.
    def collect(dataset, tid, scores, pairs, state, llm, log_dir):
        if dataset != "webshop" or str(tid) != str(row["id"]) or state.judge_count != 0:
            raise ValueError("Unexpected WebShop reference result")
        if len(scores) != count or len(pairs) != count:
            raise ValueError("Incomplete WebShop reference results")
        for i, (reward, pair) in enumerate(zip(scores, pairs, strict=True), 1):
            submitted = ctx.submissions[str(i)]
            if (
                reward != submitted["session_reward"]
                or pair[1] != submitted["session_asin"]
            ):
                raise ValueError(
                    "Saved submission differs from the author's final session readout"
                )
        ctx.event("mage_webshop_offline_result", rewards=scores, answer_pairs=pairs)

    evaluator = source.evaluate_webshop_full_context
    scope = dict(
        evaluator.__globals__,
        Webshop=lambda: env,
        FullContextShoppingAgent=ObservedAgent,
        finish_task=collect,
    )
    # The verified upstream evaluator itself builds the tasks, orders the
    # sessions, resets each environment and formats all prior purchase traces.
    evaluate = FunctionType(evaluator.__code__, scope, evaluator.__name__)
    evaluate(row, None, SimpleNamespace(max_steps=cap, debug=False), ctx.directory)


def run(ctx, chain_id):
    with _import_lock:
        source = _reference()
    env = source.Webshop(web_url=os.getenv("MAGE_WEBSHOP_URL", "http://127.0.0.1:3000"))
    _run_reference(ctx, _rows()[chain_id], source, env, ctx.step_limit)


def score(ctx, chain_id, submissions):
    answers = _rows()[chain_id]["answers"]
    outcomes, rewards, pairs = {}, {}, {}
    for i, answer in enumerate(answers, 1):
        sid = str(i)
        item = submissions.get(sid)
        if item is None:
            raise ValueError(f"Missing WebShop session result for {chain_id}/{sid}")
        reward, prediction = item["session_reward"], item["session_asin"]
        if (
            type(reward) not in (float, int)
            or not math.isfinite(reward)
            or not 0 <= reward <= 1
        ):
            raise ValueError(f"Invalid native WebShop reward for {chain_id}/{sid}")
        outcomes[sid] = int(reward >= 1)
        rewards[sid] = reward
        pairs[sid] = [answer["target_asin"], prediction]
    return {
        "scorer": "MAGE WebShop session reward >= 1 (issue 1 Full Context)",
        "outcomes": outcomes,
        "rewards": rewards,
        "answer_pairs": pairs,
        "chain_success": int(all(outcomes.values())),
    }
