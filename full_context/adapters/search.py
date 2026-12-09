"""Full visible-history port of MemoryArena's progressive Search and native tools."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import threading
import types
from urllib.parse import urlsplit

from .reasoning import load_rows
from .search_prepare import key, load_file


def catalog():
    return {
        cid: [str(i) for i in range(len(row["questions"]))]
        for cid, row in load_rows("progressive_search", 221).items()
    }


def root():
    return (
        Path(os.environ.get("MEMORYARENA_ROOT", "/workspace/MemoryArena"))
        / "env/env_systems/web_search_env"
    )


def data_dir():
    return Path(os.environ["MEMORYARENA_SEARCH_DIR"])


@lru_cache(maxsize=1)
def prompts():
    return load_file("fc_search_prompts", root() / "search_agent/prompts.py")


def external():
    from openai import OpenAI

    url = os.environ.get("MEMORYARENA_SEARCH_BASE_URL", "https://api.openai.com/v1")
    if (
        urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}
        and os.getenv("MEMORYARENA_ALLOW_EXTERNAL_SEARCH") != "1"
    ):
        raise RuntimeError(
            "Official Search requires an authorized query embedding/judge endpoint. Set MEMORYARENA_ALLOW_EXTERNAL_SEARCH=1 to authorize sending requests."
        )
    token = os.environ.get("MEMORYARENA_SEARCH_API_KEY")
    if not token and urlsplit(url).hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise RuntimeError(
            "MEMORYARENA_SEARCH_API_KEY is required for the official external endpoint"
        )
    return OpenAI(api_key=token or "local", base_url=url, timeout=120, max_retries=2)


def upstream_searcher(module_name):
    # Import only the upstream backends we select. The general registry imports
    # Tevatron, Pyserini and CUDA-related backends that this experiment never uses.
    name = "fc_memoryarena_searchers"
    package = types.ModuleType(name)
    package.__path__ = [str(root() / "searcher/searchers")]
    sys.modules[name] = package
    from importlib import import_module

    return import_module(name + "." + module_name)


class BM25:
    def __init__(self, directory):
        self.uri = (
            directory / "corpus-fts5.sqlite"
        ).resolve().as_uri() + "?mode=ro&immutable=1"
        self.local = threading.local()
        digest = (directory / "corpus.sha256").read_text().strip()
        if self.connection().execute(
            "SELECT value FROM metadata WHERE key='sha256'"
        ).fetchone() != (digest,):
            raise ValueError("BM25 database and corpus do not match")

    def connection(self):
        if not hasattr(self.local, "connection"):
            self.local.connection = sqlite3.connect(self.uri, uri=True)
        return self.local.connection

    def search(self, query, k, allowed_docids=None):
        if allowed_docids is not None:
            raise ValueError("Unexpected restricted Search")
        words = list(
            dict.fromkeys(re.findall(r"[^\W_]+", query.lower(), flags=re.UNICODE))
        )
        if not words:
            return []
        match = " OR ".join('"' + word + '"' for word in words[:128])
        rows = self.connection().execute(
            "WITH top AS MATERIALIZED (SELECT rowid, rank FROM fts WHERE fts MATCH ? "
            "ORDER BY rank, rowid LIMIT ?) SELECT docs.docid, docs.body, top.rank "
            "FROM top JOIN docs ON docs.id=top.rowid ORDER BY top.rank, top.rowid",
            (match, k),
        )
        return [{"docid": i, "text": text, "score": -rank} for i, text, rank in rows]

    def get_document(self, docid):
        row = (
            self.connection()
            .execute("SELECT body FROM docs WHERE docid=?", (docid,))
            .fetchone()
        )
        return {"docid": docid, "text": row[0]} if row else None


_handler_lock = threading.Lock()


@lru_cache(maxsize=2)
def _make_handler(backend):
    from transformers import AutoTokenizer
    from .upstream_components import search_handler_type

    directory = data_dir()
    if backend == "official":
        official = upstream_searcher("openai_searcher").OpenAISearcher
        # Use official loader / embeddings / multi-shard FAISS implementation.
        # Explicit client injection keeps actor and external credential scopes separate.
        s = official.__new__(official)
        s.args = types.SimpleNamespace(
            index_path=str(directory / "shard*.index"),
            id_map_path=str(directory / "shard*_id_map.json"),
            corpus_path=str(directory / "corpus.jsonl"),
        )
        s.client = external()
        s.openai_model = "text-embedding-3-small"
        s.provider = "openai"
        s._embedding_base_url = str(s.client.base_url)
        s.indexes = []
        s.id_maps = []
        s._load_faiss_indexes()
        s._load_id_maps()
        if not all(
            i.ntotal == len(ids) and i.d == 1536
            for i, ids in zip(s.indexes, s.id_maps, strict=True)
        ):
            raise ValueError(
                "FAISS vectors and id maps do not match text-embedding-3-small"
            )
        s._load_corpus()
    elif backend == "bm25":
        base = upstream_searcher("base").BaseSearcher
        s = BM25(directory)
        s.search_description = base.search_description.__get__(s)
        s.get_document_description = base.get_document_description.__get__(s)
    else:
        raise ValueError(f"Unknown Search backend: {backend}")
    h = search_handler_type(AutoTokenizer)(s, k=10, include_get_document=True)
    h.snippet_max_tokens = 512
    h.tokenizer = AutoTokenizer.from_pretrained(
        os.environ.get(
            "MEMORYARENA_SNIPPET_TOKENIZER", str(directory / "snippet_tokenizer")
        ),
        local_files_only=True,
    )
    return h


def handler():
    with _handler_lock:
        return _make_handler(os.getenv("MEMORYARENA_SEARCH_BACKEND", "bm25"))


def run(ctx, chain_id):
    h = handler()
    tools = h.get_tool_definitions()
    row = load_rows("progressive_search", 221)[chain_id]
    ctx.event(
        "retrieval_configuration",
        backend=os.getenv("MEMORYARENA_SEARCH_BACKEND", "bm25"),
        corpus_sha256=(data_dir() / "corpus.sha256").read_text().strip(),
        top_k=10,
        snippet_tokens=512,
    )
    for j, q in enumerate(row["questions"]):
        sub = str(j)
        ctx.begin(sub)
        ctx.messages.append(
            {"role": "user", "content": prompts().format_query(q, "QUERY_TEMPLATE")}
        )
        answer = ""
        counts = {"search": 0, "get_document": 0}
        ids = []
        reason = "step_limit"
        for _ in range(30):
            msg = ctx.ask(ctx.messages, tools=tools)
            ctx.messages.append(msg)
            if not msg.get("tool_calls"):
                answer = msg.get("content") or ""
                reason = "final"
                if not answer.strip() and ctx.last_finish_reason == "length":
                    reason = "length"
                break
            for call in msg["tool_calls"]:
                fn = call["function"]
                name = fn["name"]
                field = {"search": "query", "get_document": "docid"}.get(name)
                # The official client's counter increments on assistant calls,
                # including a named call that subsequently returns an error.
                if field:
                    counts[name] += 1
                try:
                    args = json.loads(fn["arguments"])
                    if (
                        field is None
                        or set(args) != {field}
                        or not isinstance(args[field], str)
                    ):
                        raise ValueError("unknown tool or invalid arguments")
                except (KeyError, TypeError, ValueError) as exc:
                    out = f"Error executing {name}: {exc}"
                else:
                    # Data/embedding outages propagate as infrastructure failures.
                    out = h.execute_tool(name, args)
                    value = json.loads(out)
                    if name == "search":
                        ids.extend(str(doc["docid"]) for doc in value)
                    elif "docid" in value:
                        ids.append(str(value["docid"]))
                ctx.event(
                    "search_tool_observation",
                    subtask=sub,
                    tool=name,
                    call_id=call["id"],
                    accepted=field is not None
                    and not out.startswith("Error executing "),
                    observation=out,
                )
                ctx.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "name": name,
                        "content": out,
                    }
                )
        ctx.end(
            sub,
            {"answer": answer, "tool_counts": counts, "retrieved_docids": ids},
            stop_reason=reason,
        )


@lru_cache(maxsize=1)
def references():
    refs = {}
    with (data_dir() / "references.jsonl").open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            question = key(row["query"])
            if question in refs and refs[question]["answer"] != row["answer"]:
                raise ValueError("Ambiguous original BrowseComp question")
            refs[question] = row
    return refs


@lru_cache(maxsize=1)
def grader():
    path = root()
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    return load_file("fc_search_judge", path / "evaluate_with_openai.py")


@lru_cache(maxsize=1)
def matcher():
    return load_file(
        "fc_mage_matcher",
        Path(os.environ.get("MAGE_ROOT", "/workspace/MAGE"))
        / "benchmark/websearch/search_env.py",
    )


def local_verdict(raw):
    # An unanchored search for "correct: yes" also matches "incorrect: yes"
    # or a quoted phrase in the explanation. The local judge uses the official
    # rubric and must actually emit its dedicated correct field.
    values = []
    for line in (raw or "").splitlines():
        line = line.strip().replace("**", "").replace("__", "")
        if not re.match(r"^correct\s*:", line, re.I):
            continue
        match = re.fullmatch(r"correct\s*:\s*(yes|no)[.!]?", line, re.I)
        if not match:
            return None
        values.append(match.group(1).lower())
    return int(values[0] == "yes") if len(values) == 1 else None


def _reference_data(chain_id):
    row = load_rows("progressive_search", 221)[chain_id]
    final_ref = references().get(key(row["questions"][-1]))
    if final_ref is None:
        raise ValueError(
            f"No original BrowseComp question matching progressive_search chain {chain_id}; check pinned dataset"
        )
    return row, final_ref


def comparison_metadata(chain_ids):
    extract = matcher().extract_exact_answer
    result = {}
    for chain_id in chain_ids:
        row, final_ref = _reference_data(chain_id)
        last = len(row["questions"]) - 1
        result[chain_id] = {
            str(j): {
                "question": question,
                "primary_reference": final_ref["answer"] if j == last else reference,
                "secondary_reference": extract(reference),
            }
            for j, (question, reference) in enumerate(
                zip(row["questions"], row["answers"], strict=True)
            )
        }
    return result


def score(ctx, chain_id, submissions, *, mode=None):
    mode = mode or os.getenv("MEMORYARENA_SEARCH_SCORER", "qwen")
    if mode not in {"official", "qwen", "mage-match"}:
        raise ValueError(f"Unknown Search scorer: {mode}")
    row, final_ref = _reference_data(chain_id)
    n = len(row["questions"])
    outcomes = {}
    calls = 0
    for j, (q, aux_ref) in enumerate(
        zip(row["questions"], row["answers"], strict=True)
    ):
        sub = str(j)
        if sub in ctx.forced_zero:
            outcomes[sub] = 0
            continue
        if sub not in submissions:
            outcomes[sub] = None
            continue
        item = submissions[sub]
        answer = item["answer"]
        calls += item["tool_counts"]["search"]
        if not answer.strip():
            outcomes[sub] = 0
            continue
        ref = final_ref["answer"] if j == n - 1 else aux_ref
        if mode == "mage-match":
            # MAGE's reference strings are verbose and use Exact Answer lines;
            # use the MAGE bundle reference even for its final question.
            m = matcher()
            expected_answer = m.extract_exact_answer(aux_ref)
            extracted_answer = m.extract_exact_answer(answer)
            outcomes[sub] = int(m.answer_matches(extracted_answer, expected_answer))
            ctx.event(
                "offline_search_match",
                subtask=sub,
                parsed=outcomes[sub],
                mode=mode,
                extracted_answer=extracted_answer,
                reference=expected_answer,
            )
        else:
            g = grader()
            prompt = g.create_judge_prompt(q, answer, ref)
            if mode == "official":
                response = g.call_openai_judge(external(), prompt, "gpt-4.1", 8000)
                raw = response.output_text
                ctx.event(
                    "offline_search_api",
                    subtask=sub,
                    response=response.model_dump(mode="json"),
                )
            else:
                raw = ctx.judge([{"role": "user", "content": prompt}], subtask=sub)
            v = g.parse_judge_response(raw)
            if mode == "qwen":
                outcomes[sub] = local_verdict(raw)
            else:
                outcomes[sub] = (
                    int(v["correct"])
                    if not v["parse_error"] and v["correct"] is not None
                    else None
                )
            ctx.event(
                "offline_search_judge",
                subtask=sub,
                mode=mode,
                raw=raw,
                parsed=v,
                scored_verdict=outcomes[sub],
            )
    final_calls = (
        (submissions.get(str(n - 1)) or {}).get("tool_counts", {}).get("search", 0)
    )
    if ctx.forced_zero and hasattr(ctx, "source_directory"):
        # A window stop may follow a named search attempt but precede ctx.end.
        # Count these actual searches without mistaking skipped tasks for model calls.
        import gzip

        with gzip.open(
            ctx.source_directory / "trace.jsonl.gz", "rt", encoding="utf-8"
        ) as stream:
            for line in stream:
                event = json.loads(line)
                if (
                    event.get("kind") != "search_tool_observation"
                    or event["subtask"] not in ctx.forced_zero
                ):
                    continue
                if event["tool"] == "search":
                    calls += 1
                    if event["subtask"] == str(n - 1):
                        final_calls += 1
    return {
        "outcomes": outcomes,
        "scorer": mode,
        "final_accuracy": outcomes[str(n - 1)],
        "search_calls": final_calls,
        "all_subtask_search_calls": calls,
        "backend": os.getenv("MEMORYARENA_SEARCH_BACKEND", "bm25"),
        "reference_query_id": str(final_ref["query_id"]),
        "subtask_scoring": (
            "MAGE public string matching on each bundle reference"
            if mode == "mage-match"
            else "diagnostic extension of final-query grader to intermediate questions"
        ),
    }
