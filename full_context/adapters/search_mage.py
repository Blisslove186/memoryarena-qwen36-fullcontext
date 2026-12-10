"""Progressive Search with MAGE's hybrid environment and immutable ReAct submissions."""

import ast
from functools import lru_cache
import inspect
import json
import os
import re
from textwrap import dedent
from threading import Lock
from types import SimpleNamespace

from .mage_react import baseline_examples, load_mage_module, run_subtask
from .reasoning import load_rows


_environment_lock = Lock()


def catalog():
    return {
        cid: [str(index) for index in range(len(row["questions"]))]
        for cid, row in load_rows("progressive_search", 221).items()
    }


@lru_cache(maxsize=1)
def _environment():
    module = load_mage_module("websearch", "search_env")
    return module.BrowseCompPlusEnv(
        search_mode="hybrid",
        bm25_index_path=os.environ["MAGE_SEARCH_BM25_INDEX"],
        faiss_index_glob=os.environ["MAGE_SEARCH_FAISS_GLOB"],
        embed_api_url=os.environ["VLLM_EMBEDDING_URL"],
    )


def environment():
    # All eight workers share the same read-only indexes. lru_cache alone
    # can call the initializer concurrently on a cold cache.
    with _environment_lock:
        return _environment()


@lru_cache(maxsize=1)
def role_and_constraint(agent):
    """Read the literal prompt arguments from the pinned upstream constructor."""
    nodes = ast.walk(ast.parse(dedent(inspect.getsource(agent.__init__))))
    (constructor,) = [
        n
        for n in nodes
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "__init__"
        and any(k.arg == "role" for k in n.keywords)
    ]
    prompts = {
        kw.arg: ast.literal_eval(kw.value)
        for kw in constructor.keywords
        if kw.arg in ("role", "constraint")
    }
    return prompts["role"], prompts["constraint"]


def task_instruction(agent, questions, index, records):
    """Reuse upstream wording with only submitted records and no rejected candidates."""
    tree = SimpleNamespace(
        active_records=lambda: records,
        active_steps=lambda: list(range(len(records))),
        records={},
    )
    state = SimpleNamespace(
        full_question=questions[-1],
        subtask_answers=range(len(questions)),
        subtask_goals=questions[:index],
        subtask_tree=tree,
    )
    context = SimpleNamespace(
        shared_state=state,
        question=questions[index],
        subtask_idx=index,
        is_final_question=index == len(questions) - 1,
        _backtrace_context=[],
    )
    instruction = agent._build_task_instruction(context)
    instruction = instruction.replace(
        " (you can Backtrace to a step to undo if needed)", ""
    )
    # The original step numbers identify nodes in the MAGE tree. Only the
    # original sub-question IDs exist in this run.
    return re.sub(r"(?m)^(  )\[Step \d+\] (Sub-Q \d+:)", r"\1\2", instruction)


def run(ctx, chain_id):
    module = load_mage_module("websearch", "search_mage_agent")
    agent = module.SearchMAGEAgent
    env = environment()
    role, constraint = role_and_constraint(agent)
    examples = baseline_examples(agent, env=env)
    questions = load_rows("progressive_search", 221)[chain_id]["questions"]
    ctx.event(
        "retrieval_configuration",
        backend="mage-hybrid",
        nominal_k=env.search_top_k,
        snippet_character_budget=env.snippet_max_chars,
        action_thinking=False,
    )
    previous, records = [], []
    for index in range(len(questions)):
        sub = str(index)
        ctx.begin(sub)
        instruction = task_instruction(agent, questions, index, records)
        ctx.event(
            "mage_search_task", original_goal=questions[index], instruction=instruction
        )
        actions = [module.SearchAction(env), module.GetDocumentAction(env)]
        raw, reason, chain = run_subtask(
            ctx,
            instruction=instruction,
            role=role,
            actions=actions,
            previous=previous,
            max_steps=30,
            constraint=constraint,
            examples=examples,
            thinking=False,
        )
        answer, cited = module._parse_finish_response((raw or module.EMPTY_TAG).strip())
        answer = answer or module.EMPTY_TAG
        # The MAGE completion hook removes nonexistent citations. Preserve the
        # submitted IDs as well. A diagnostic lookup does not count as a read
        # by the actor and its document body never enters the prompt.
        valid_cited = [
            docid
            for docid in cited
            if "error" not in json.loads(env.get_document(docid))
        ]
        submission = {
            "answer": answer,
            "raw_finish": raw,
            "cited_docids": cited,
            "corpus_valid_cited_docids": valid_cited,
        }
        # Use the original goal once per historical fragment. The current
        # upstream instruction already repeats the main question and compact
        # prior-answer list; preserving that scaffolding again compounds it.
        trace = questions[index] + "\n" + chain
        ctx.end(sub, submission, stop_reason=reason, mage_react_trace=trace)
        records.append(
            SimpleNamespace(subtask_idx=index, answer_text=answer, docids=valid_cited)
        )
        previous.append(trace)


def score(ctx, chain_id, submissions):
    row = load_rows("progressive_search", 221)[chain_id]
    module = load_mage_module("websearch", "search_env")
    outcomes = {}
    pairs = {}
    for i, reference in enumerate(row["answers"]):
        sub = str(i)
        item = submissions.get(sub)
        if item is None:
            raise ValueError(f"Missing Search subtask result for {chain_id}/{sub}")
        expected = module.extract_exact_answer(reference)
        predicted = module.extract_exact_answer(item["answer"])
        pairs[sub] = [expected, predicted]
        outcomes[sub] = int(module.answer_matches(predicted, expected))
        ctx.event(
            "offline_search_match",
            subtask=sub,
            mode="mage-match",
            parsed=outcomes[sub],
            extracted_answer=predicted,
            reference=expected,
        )
    final = str(len(row["answers"]) - 1)
    return {
        "outcomes": outcomes,
        "final_accuracy": outcomes[final],
        "scorer": "mage-match",
        "backend": "mage-hybrid",
        "answer_pairs": pairs,
        "subtask_scoring": "MAGE short-answer matching on each frozen bundle reference",
    }
