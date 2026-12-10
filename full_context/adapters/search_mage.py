"""Progressive Search with MAGE's hybrid environment and immutable ReAct submissions."""

import ast
from functools import lru_cache
import gzip
import inspect
import json
import os
import re
from textwrap import dedent
from threading import Lock
from types import SimpleNamespace

from . import search as legacy
from .mage_react import baseline_examples, load_mage_module, run_subtask
from .reasoning import load_rows


catalog = legacy.catalog
_environment_lock = Lock()


@lru_cache(maxsize=1)
def _environment():
    module = load_mage_module("websearch", "search_env")
    # Keep the router and ranking in the pinned upstream implementation. A
    # hung local embedding service must surface as a recoverable infrastructure
    # error. This only wraps requests in the upstream Search module.
    import requests

    def post_embedding(url, **kwargs):
        with requests.Session() as session:
            session.trust_env = False
            return session.post(url, timeout=(5, 180), **kwargs)

    module.requests = SimpleNamespace(post=post_embedding)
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
    role = "\n".join(
        line
        for line in prompts["role"].split("\n")
        if not line.lstrip().startswith("- Store brief notes")
    )
    return role, prompts["constraint"]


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


def search_examples(agent, env):
    examples = baseline_examples(agent, env=env)
    for _, chain, _ in examples:
        for action, _ in chain:
            if action is not None and action.name == "Think":
                # Three example thoughts in the pinned source still tell the
                # actor to Store. Keep their observations and next search plan.
                thought = action.params["response"]
                thought = thought.replace("Store this failed query and try", "Try")
                action.params["response"] = re.sub(r" Store this [^.]+\.", "", thought)
    return examples


class Evidence:
    """Track only results actually returned to the actor during this subtask."""

    def __init__(self, ctx, sub):
        self.ctx, self.sub = ctx, sub
        self.counts = {"search": 0, "get_document": 0}
        self.hits, self.reads = [], []

    def wrap(self, action_type, env):
        evidence = self

        class Observed(action_type):
            def __call__(self, *args, **kwargs):
                name = self.action_name
                evidence.counts[name] += 1
                try:
                    result = super().__call__(*args, **kwargs)
                except TypeError as error:
                    evidence.record(name, None, str(error))
                    raise
                evidence.record(name, result)
                return result

        return Observed(env)

    def record(self, name, result, error=None):
        try:
            payload = json.loads(result) if result is not None else None
        except json.JSONDecodeError:
            payload = None  # Upstream returns a plain string for invalid parameters.
        if name == "search" and isinstance(payload, list):
            self.hits.extend(str(d["docid"]) for d in payload)
        if name == "get_document" and isinstance(payload, dict) and "text" in payload:
            self.reads.append(str(payload["docid"]))
        self.ctx.event(
            "search_tool_observation",
            subtask=self.sub,
            tool=name,
            observation=result if error is None else error,
        )


def run(ctx, chain_id):
    module = load_mage_module("websearch", "search_mage_agent")
    agent = module.SearchMAGEAgent
    env = environment()
    role, constraint = role_and_constraint(agent)
    examples = search_examples(agent, env)
    questions = load_rows("progressive_search", 221)[chain_id]["questions"]
    ctx.event(
        "retrieval_configuration",
        backend="mage-hybrid",
        nominal_k=env.search_top_k,
        snippet_character_budget=env.snippet_max_chars,
        action_thinking=False,
    )
    previous, records = [], []
    first_hit, first_read = {}, {}
    for index in range(len(questions)):
        sub = str(index)
        ctx.begin(sub)
        instruction = task_instruction(agent, questions, index, records)
        ctx.event(
            "mage_search_task", original_goal=questions[index], instruction=instruction
        )
        evidence = Evidence(ctx, sub)
        actions = [
            evidence.wrap(cls, env)
            for cls in (module.SearchAction, module.GetDocumentAction)
        ]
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
        answer, cited = module._parse_finish_response(raw)
        for docid in evidence.hits:
            first_hit.setdefault(docid, sub)
        for docid in evidence.reads:
            first_read.setdefault(docid, sub)
        # The MAGE completion hook removes nonexistent citations. Preserve the
        # submitted IDs as well. A diagnostic lookup does not count as a read
        # by the actor and its document body never enters the prompt.
        known_citations = {
            docid
            for docid in dict.fromkeys(cited)
            if docid in first_hit
            or docid in first_read
            or "error" not in json.loads(env.get_document(docid))
        }
        valid_cited = [docid for docid in cited if docid in known_citations]
        provenance = [
            {
                "docid": docid,
                "first_returned_in_search": first_hit.get(docid),
                "first_document_read": first_read.get(docid),
                "read_in_this_subtask": docid in evidence.reads,
                "exists_in_corpus": docid in known_citations,
            }
            for docid in cited
        ]
        submission = {
            "answer": answer,
            "raw_finish": raw,
            "cited_docids": cited,
            "corpus_valid_cited_docids": valid_cited,
            "citation_provenance": provenance,
            "tool_counts": evidence.counts,
            "retrieved_docids": evidence.hits,
            "read_docids": evidence.reads,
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


def score(ctx, chain_id, submissions, *, mode=None):
    if mode == "qwen":
        result = legacy.score(ctx, chain_id, submissions, mode="qwen")
        result["backend"] = "mage-hybrid"
        return result
    if mode not in (None, "mage-match"):
        raise ValueError(f"Unknown Search v3 scorer: {mode}")
    row = load_rows("progressive_search", 221)[chain_id]
    module = legacy.matcher()
    outcomes = {}
    search_calls = {}
    for i, reference in enumerate(row["answers"]):
        sub = str(i)
        item = submissions.get(sub)
        search_calls[sub] = item["tool_counts"]["search"] if item else 0
        if sub in ctx.forced_zero:
            outcomes[sub] = 0
        elif item is None:
            outcomes[sub] = None
        else:
            expected = module.extract_exact_answer(reference)
            predicted = module.extract_exact_answer(item["answer"])
            outcomes[sub] = int(
                bool(predicted) and module.answer_matches(predicted, expected)
            )
            ctx.event(
                "offline_search_match",
                subtask=sub,
                mode="mage-match",
                parsed=outcomes[sub],
                extracted_answer=predicted,
                reference=expected,
            )
    if ctx.forced_zero and hasattr(ctx, "source_directory"):
        with gzip.open(
            ctx.source_directory / "trace.jsonl.gz", "rt", encoding="utf8"
        ) as stream:
            for line in stream:
                event = json.loads(line)
                if (
                    event["kind"] == "search_tool_observation"
                    and event["tool"] == "search"
                    and event["subtask"] in ctx.forced_zero
                ):
                    search_calls[event["subtask"]] += 1
    final = str(len(row["answers"]) - 1)
    return {
        "outcomes": outcomes,
        "final_accuracy": outcomes[final],
        "scorer": "mage-match",
        "backend": "mage-hybrid",
        "search_calls": search_calls[final],
        "all_subtask_search_calls": sum(search_calls.values()),
        "subtask_scoring": "MAGE short-answer matching on each frozen bundle reference",
    }


def comparison_metadata(chain_ids):
    data = legacy.comparison_metadata(chain_ids)
    for metadata in data.values():
        for sub in metadata.values():
            sub["primary_reference"], sub["secondary_reference"] = (
                sub["secondary_reference"],
                sub["primary_reference"],
            )
    return data
