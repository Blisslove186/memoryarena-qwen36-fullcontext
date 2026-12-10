"""Progressive Search with MAGE's hybrid environment and immutable ReAct submissions."""

import ast
from functools import lru_cache
import inspect
import json
import os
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


def baseline_prompts(agent, env):
    """Adapt the pinned role and few-shot examples before any live interaction."""
    role, constraint = role_and_constraint(agent)
    role = "".join(
        line for line in role.splitlines(keepends=True)
        if not line.startswith("- Store brief notes for failed searches ")
    )
    # _build_examples constructs fresh actions. Edit only the three authored
    # Think examples; a live action or observation may legitimately say Store.
    examples = baseline_examples(agent, env=env)
    for _, chain, _ in examples:
        for action, _ in chain:
            if action is not None and action.name == "Think":
                text = action.params["response"]
                text = text.replace(
                    " Store this failed query and try a different subset.",
                    " Try a different subset.",
                )
                text = text.removesuffix(" Store this irrelevant document.")
                action.params["response"] = text.removesuffix(" Store this finding.")
    return role, constraint, examples


def task_instruction(agent, questions, index):
    """Use the upstream task wording with prior submissions available only in the trace."""
    tree = SimpleNamespace(
        active_records=tuple,
        active_steps=tuple,
        records={},
    )
    state = SimpleNamespace(
        full_question=questions[-1],
        subtask_answers=range(len(questions)),
        subtask_goals=(),
        subtask_tree=tree,
    )
    context = SimpleNamespace(
        shared_state=state,
        question=questions[index],
        subtask_idx=index,
        is_final_question=index == len(questions) - 1,
        _backtrace_context=[],
    )
    return agent._build_task_instruction(context)


def run(ctx, chain_id):
    module = load_mage_module("websearch", "search_mage_agent")
    agent = module.SearchMAGEAgent
    env = environment()
    role, constraint, examples = baseline_prompts(agent, env)
    questions = load_rows("progressive_search", 221)[chain_id]["questions"]
    ctx.event(
        "retrieval_configuration",
        backend="mage-hybrid",
        nominal_k=env.search_top_k,
        snippet_character_budget=env.snippet_max_chars,
        action_thinking=True,
    )
    previous = []
    for index in range(len(questions)):
        sub = str(index)
        ctx.begin(sub)
        instruction = task_instruction(agent, questions, index)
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
        # Carry the goal and full action/observation trace, including Finish
        # and its submitted citations, into every subsequent subtask.
        trace = questions[index] + "\n" + chain
        ctx.end(sub, submission, stop_reason=reason, mage_react_trace=trace)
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
