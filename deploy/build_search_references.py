"""Rebuild the 221 private Search scoring references from pinned local assets."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import pyarrow.parquet as pq


TASKS_SHA256 = "b445ee36fa3ccb9ad08eae9e7adda86bbc64f14f1e2a0682a8b2085cdb8e4c0e"
OUTPUT_SHA256 = "30f47bc2b28652c9a62611cc66713688fb45fd6dae97bff80c14df7fcce304a0"
SHARDS = Path(__file__).parent / "assets/search-queries.json"
DECRYPTOR = "env/env_systems/web_search_env/scripts_build_index/decrypt_dataset.py"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(queries, tasks, output, memoryarena):
    if output.exists():
        if sha256(output) != OUTPUT_SHA256:
            raise ValueError(f"Existing reference file differs from the pinned result: {output}")
        return

    if sha256(tasks) != TASKS_SHA256:
        raise ValueError(f"Unexpected progressive_search task revision: {tasks}")
    with tasks.open(encoding="utf-8") as stream:
        ordered = [" ".join(json.loads(line)["questions"][-1].split()) for line in stream]
    required = set(ordered)
    if len(ordered) != 221 or len(required) != 221:
        raise ValueError("Expected exactly 221 distinct final task questions")

    spec = importlib.util.spec_from_file_location("browsecomp_decrypt", memoryarena / DECRYPTOR)
    decryptor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(decryptor)
    matched = {}
    query_ids = set()
    for item in json.loads(SHARDS.read_bytes())["items"]:
        path = queries / item["member"]
        if path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"BrowseComp-Plus shard failed verification: {path}")
        for batch in pq.ParquetFile(path).iter_batches(columns=["query_id", "query", "answer"]):
            for row in batch.to_pylist():
                question = decryptor.decrypt_string(row["query"], decryptor.DEFAULT_CANARY)
                key = " ".join(question.split())
                if key not in required:
                    continue
                query_id = str(row["query_id"])
                if key in matched or query_id in query_ids:
                    raise ValueError(f"Ambiguous pinned BrowseComp-Plus join for ID {query_id}")
                matched[key] = {
                    "query_id": query_id,
                    "query": question,
                    "answer": decryptor.decrypt_string(row["answer"], decryptor.DEFAULT_CANARY),
                }
                query_ids.add(query_id)

    if len(matched) != len(ordered):
        raise ValueError(f"Only {len(matched)} of 221 final questions have canonical references")
    # Keep source strings intact and match the original artifact's order and CRLF.
    content = "".join(json.dumps(matched[key], ensure_ascii=False) + "\r\n" for key in ordered).encode()
    if hashlib.sha256(content).hexdigest() != OUTPUT_SHA256:
        raise ValueError("Rebuilt answers or original query IDs differ from the pinned artifact")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
        stage = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            stage.unlink(missing_ok=True)
            raise
    try:
        os.link(stage, output)
    except FileExistsError:
        if sha256(output) != OUTPUT_SHA256:
            raise
    finally:
        stage.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=Path, default=Path("/study/assets/search-queries"))
    parser.add_argument("--tasks", type=Path, default=Path("/study/assets/tasks/progressive_search/data.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("/study/assets/search-runtime/references.jsonl"))
    parser.add_argument("--memoryarena", type=Path, default=Path(os.getenv("MEMORYARENA_ROOT", "/workspace/MemoryArena")))
    args = parser.parse_args()
    build(args.queries, args.tasks, args.output, args.memoryarena)
    print(f"Verified 221 scoring references at {args.output} (SHA-256 {OUTPUT_SHA256}).")
