"""Load version-checked protocol components from a separately supplied MemoryArena checkout."""

import ast
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path


def _source_class(relative_path, digest, name):
    path = (
        Path(os.environ.get("MEMORYARENA_ROOT", "/workspace/MemoryArena"))
        / relative_path
    )
    # Match Git's LF representation even in a Windows checkout with autocrlf.
    text = path.read_text(encoding="utf-8")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != digest:
        raise ValueError(
            f"Incompatible MemoryArena source: {relative_path}. Use the commit in the experiment manifest."
        )
    module = ast.parse(text, filename=str(path))
    return path, next(
        item
        for item in module.body
        if isinstance(item, ast.ClassDef) and item.name == name
    )


@lru_cache(maxsize=1)
def search_handler_type(tokenizer_type):
    # The upstream module eagerly imports optional network and dense retrieval
    # backends. Load only its tool-handler definition for the frozen BM25 run.
    path, class_node = _source_class(
        "env/env_systems/web_search_env/search_agent/openai_client.py",
        "c6c0b280b01c3ee6294eda2f2854bd752d5a106f6aef88380c39d9db956692c5",
        "SearchToolHandler",
    )
    namespace = {"__name__": __name__, "json": json, "AutoTokenizer": tokenizer_type}
    exec(
        compile(ast.Module(body=[class_node], type_ignores=[]), str(path), "exec"),
        namespace,
    )
    return namespace[class_node.name]


def _assignment(method, name):
    return next(
        s.value
        for s in method.body
        if isinstance(s, ast.Assign)
        and isinstance(s.targets[0], ast.Name)
        and s.targets[0].id == name
    )


@lru_cache(maxsize=1)
def reasoning_protocol():
    # Upstream keeps the schema and prompts as local variables and implements
    # its own completion loop. This experiment supplies its own history and
    # transport but reads the exact user-visible prompts from that source.
    path, agent = _source_class(
        "agent/math.py",
        "33faff8e13f7c12d69d375f319fa151102a8268b8a52d1795304a325e2e85141",
        "MathAgent",
    )
    methods = {m.name: m for m in agent.body if isinstance(m, ast.FunctionDef)}
    outer, nested = methods["_act_with_tools"], methods["_reasoning_with_errors"]
    system = ast.literal_eval(_assignment(outer, "system_prompt"))
    tools = ast.literal_eval(_assignment(outer, "tools"))
    # Both expressions come from the SHA-checked source. They contain only
    # literals and the local variables task and prompt.
    expressions = [
        compile(ast.Expression(_assignment(nested, name)), str(path), "eval")
        for name in ("prompt", "messages")
    ]

    def helper_messages(query):
        literals = {"__builtins__": {}}
        prompt = eval(expressions[0], literals, {"task": query})
        return eval(expressions[1], literals, {"prompt": prompt})

    return system, tools, helper_messages
