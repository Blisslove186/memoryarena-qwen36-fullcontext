"""Qualify MAGE's real Lucene+CPU FAISS environment before admitting Search tasks."""
import argparse
import glob
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


MODEL = "Qwen/Qwen3-Embedding-8B"
MODEL_REVISION = "1d8ad4ca9b3dd8059ad90a75d4983776a23d44af"
INDEX_REVISION = "b3f37f70c33829eb09d04784a54277a31871fd63"
QUERY = "Which city is home to the University of Oxford?"


def verify(live):
    import requests
    from importlib import metadata

    sys.path.insert(0, str(Path(os.environ["MAGE_ROOT"]) / "benchmark/websearch"))
    from search_env import BrowseCompPlusEnv, DEFAULT_QUERY_PREFIX

    shard_pattern = os.environ["MAGE_SEARCH_FAISS_GLOB"]
    if len(glob.glob(shard_pattern)) != 4:
        raise RuntimeError("Expected four complete Qwen3-Embedding-8B dense shards")
    env = BrowseCompPlusEnv(
        search_mode="hybrid",
        bm25_index_path=os.environ["MAGE_SEARCH_BM25_INDEX"],
        faiss_index_glob=shard_pattern,
        embed_api_url=os.environ["VLLM_EMBEDDING_URL"],
    )
    index = env._faiss_index
    n = int(index.ntotal)
    if n != 100195 or index.d != 4096 or len(set(env._faiss_lookup)) != n:
        raise RuntimeError("Invalid FAISS length, dimensionality or document mapping")
    if env._lucene_searcher.num_docs != n:
        raise RuntimeError("Lucene and dense document counts disagree")
    sparse = json.loads(env.bm25_search(QUERY, 6))
    if len(sparse) != 6 or not all(hit["snippet"] for hit in sparse):
        raise RuntimeError("Lucene control failed")
    for docid in (env._faiss_lookup[0], env._faiss_lookup[-1], sparse[0]["docid"]):
        if not json.loads(env.get_document(docid)).get("text"):
            raise RuntimeError("Could not read indexed document %s" % docid)
    receipt = {
        "backend": "mage-hybrid", "live": live, "documents": n, "dimensions": index.d,
        "embedding_model": MODEL, "index_revision": INDEX_REVISION,
        "java": subprocess.check_output(
            [str(Path(os.environ["JAVA_HOME"]) / "bin/java"), "-version"],
            stderr=subprocess.STDOUT, text=True,
        ).splitlines()[0],
        "pyserini": metadata.version("pyserini"),
        "faiss_cpu": metadata.version("faiss-cpu"), "sparse_control": [x["docid"] for x in sparse],
    }
    if live:
        url = os.environ["VLLM_EMBEDDING_URL"]
        from urllib.parse import urlsplit
        parsed = urlsplit(url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost", "::1") or parsed.path != "/v1/embeddings":
            raise ValueError("Embedding service must be a local OpenAI-compatible endpoint")
        client = requests.Session()
        client.trust_env = False
        service = client.get(url.rsplit("/", 1)[0] + "/models", timeout=10)
        service.raise_for_status()
        if not any(row["id"] == MODEL for row in service.json()["data"]):
            raise RuntimeError("Incorrect embedding model ID")
        response = client.post(url, json={"model": MODEL, "input": DEFAULT_QUERY_PREFIX + QUERY}, timeout=90)
        response.raise_for_status()
        vector = np.asarray(response.json()["data"][0]["embedding"], dtype=np.float32)
        if vector.shape != (4096,) or not np.isfinite(vector).all() or abs(np.linalg.norm(vector) - 1) > 0.02:
            raise RuntimeError("Invalid query embedding dimensions, values or normalization")
        dense = json.loads(env.embedding_search(QUERY, 6))
        joint = json.loads(env.search(QUERY))
        ids = list(dict.fromkeys(x["docid"] for x in sparse + dense))
        if len(dense) != 6 or not all(x["snippet"] for x in dense) or [x["docid"] for x in joint] != ids:
            raise RuntimeError("Native hybrid retrieval control failed")
        content = json.loads(env.get_document(dense[0]["docid"]))
        if not content.get("text"):
            raise RuntimeError("Dense document missing")
        receipt.update(dense_control=[x["docid"] for x in dense], hybrid_control=ids,
                       source=os.environ.get("MAGE_EMBEDDING_SOURCE", "provided-local"),
                       dimension_and_norm_checked=True)
        if receipt["source"] == "managed":
            receipt["embedding_revision"] = MODEL_REVISION
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    phase = p.add_mutually_exclusive_group(required=True)
    phase.add_argument("--cpu", action="store_true")
    phase.add_argument("--live", action="store_true")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    data = verify(args.live)
    if args.output.exists() and json.loads(args.output.read_bytes()) != data:
        raise RuntimeError("Search control changed. Use a fresh study for a different profile.")
    pending = args.output.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(args.output)


if __name__ == "__main__":
    main()
