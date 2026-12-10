"""Use the public MAGE BaseAgent to replay the complete visible ReAct history."""

import importlib
from pathlib import Path
import os
import sys
import threading
from types import SimpleNamespace

from ..actions import ModelActionGuard


HISTORY_BEGIN = "[Previous subtask traces]"
HISTORY_END = "[End of previous subtask traces]"
_import_lock = threading.RLock()


def load_mage_module(domain, module_name):
    """The pinned upstream code imports domain modules by their unqualified names."""
    root = Path(os.environ["MAGE_ROOT"]).resolve()
    with _import_lock:
        for path in (root, root / "benchmark/math", root / "benchmark" / domain):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        module = importlib.import_module(module_name)
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise ImportError(f"{module_name} was loaded outside pinned MAGE_ROOT")
        return module


def render_history(previous):
    if not previous:
        return ""
    return f"{HISTORY_BEGIN}\n" + "\n\n".join(previous) + f"\n{HISTORY_END}\n\n"


def baseline_examples(agent_class, **attrs):
    """Capture the upstream authored examples before the method constructs a tree."""
    examples = []

    def add_example(task, action_chain, example_type="action"):
        visible = [
            (act, obs)
            for act, obs in action_chain
            if act is None or act.name not in ("Store", "Backtrace")
        ]
        examples.append((task, visible, example_type))

    agent_class._build_examples(SimpleNamespace(add_example=add_example, **attrs))
    return examples


def run_subtask(
    ctx, *, instruction, role, actions, previous, max_steps, constraint=None,
    agent_instruction=None, examples=(), thinking=True,
):
    from agentcore.agents.BaseAgent import BaseAgent
    from agentcore.commons import TaskPackage
    from agentcore.logging.terminal_logger import AgentLogger
    from agentcore.prompts.prompt_utils import action_chain_format

    history = render_history(previous)
    task = TaskPackage(instruction=history + instruction)
    initial_kwargs = {}
    if constraint is not None:
        initial_kwargs["constraint"] = constraint
    if agent_instruction is not None:
        initial_kwargs["instruction"] = agent_instruction

    class FullContextAgent(ModelActionGuard, BaseAgent):
        def llm_layer(self, prompt):
            current_trace = action_chain_format(self.short_term_memory.get_action_chain(task))
            return ctx.ask_react(prompt, history, current_trace, thinking=thinking)

        def forward(self, task, action):
            observation = super().forward(task, action)
            ctx.event(
                "mage_action", name=action.name, parameters=action.params,
                valid=action.valid, observation=observation, input_status=self.action_input_status,
                finish_reason=ctx.last_finish_reason,
            )
            return observation

    class TraceOnlyLogger(AgentLogger):
        def __save_log__(self, log_str):
            # Context already keeps the unabridged prompt, response and observation.
            return None

    agent = FullContextAgent(
        name="full_context", role=role, llm=None, actions=actions,
        logger=TraceOnlyLogger(FLAG_PRINT=False), max_exec_steps=max_steps, **initial_kwargs,
    )
    for example in examples:
        agent.add_example(*example)
    agent(task)
    chain = agent.short_term_memory.get_action_chain(task)
    if task.completion == "completed":
        return task.answer, "finish", action_chain_format(chain)
    return "", "step_limit", action_chain_format(chain)
