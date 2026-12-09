"""Build offline Search assets from the pinned official Parquet files, CPU only."""

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sqlite3
import uuid


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(directory, columns):
    import pyarrow.parquet as pq

    files = sorted(Path(directory).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No Parquet below {directory}")
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64, columns=columns):
            yield from batch.to_pylist()


def key(question):
    return " ".join(question.split())


def prepare(corpus_dir, reference_dir, dest, build_bm25=False):
    root = Path(os.environ.get("MEMORYARENA_ROOT", "/workspace/MemoryArena"))
    root = root / "env/env_systems/web_search_env"
    dest = Path(dest)
    dest.mkdir(exist_ok=True, parents=True)

    def fresh_file(target):
        return target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")

    target = dest / "references.jsonl"
    if reference_dir and not target.exists():
        decrypt = load_file(
            "fc_decrypt", root / "scripts_build_index/decrypt_dataset.py"
        )
        temp = fresh_file(target)
        try:
            with temp.open("x", encoding="utf8") as f:
                for row in rows(reference_dir, ["query_id", "query", "answer"]):
                    d = decrypt.transform_decrypt(
                        row, decrypt.DEFAULT_CANARY, {"query_id"}
                    )
                    print(json.dumps(d, ensure_ascii=False), file=f)
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    target = dest / "corpus.jsonl"
    if not target.exists():
        temp = fresh_file(target)
        try:
            with temp.open("x", encoding="utf8") as f:
                for row in rows(corpus_dir, ["docid", "text"]):
                    print(
                        json.dumps(
                            {"docid": str(row["docid"]), "text": row["text"]},
                            ensure_ascii=False,
                        ),
                        file=f,
                    )
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    (dest / "corpus.sha256").write_text(digest + "\n")
    if build_bm25:
        build_fts(dest, digest)
    return digest


def build_fts(dest, digest):
    dest = Path(dest)
    db = dest / "corpus-fts5.sqlite"
    if db.exists():
        with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as c:
            check = c.execute(
                "SELECT value FROM metadata WHERE key='sha256'"
            ).fetchone()
        if check != (digest,):
            raise ValueError(
                f"Existing BM25 database was built for another corpus: {db}"
            )
        return
    tmp = db.with_name(f".{db.name}.{uuid.uuid4().hex}.tmp")
    try:
        conn = sqlite3.connect(tmp)
        try:
            conn.execute("PRAGMA journal_mode=OFF")
            conn.execute("PRAGMA synchronous=OFF")
            conn.execute(
                "CREATE TABLE docs (id INTEGER PRIMARY KEY,docid TEXT UNIQUE NOT NULL,body TEXT NOT NULL)"
            )
            conn.execute(
                "CREATE VIRTUAL TABLE fts USING fts5(body,content='docs',content_rowid='id',tokenize='unicode61')"
            )
            with (dest / "corpus.jsonl").open(encoding="utf8") as stream:
                conn.executemany(
                    "INSERT INTO docs(docid,body) VALUES (?,?)",
                    (
                        (str(row["docid"]), row["text"])
                        for row in map(json.loads, stream)
                    ),
                )
            conn.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
            conn.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT)")
            conn.execute("INSERT INTO metadata VALUES ('sha256',?)", (digest,))
            conn.commit()
        finally:
            conn.close()
        tmp.replace(db)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument(
        "--references", help="optional when building only the retrieval index"
    )
    p.add_argument("--dest", required=True)
    p.add_argument("--bm25", action="store_true")
    a = p.parse_args()
    print("Corpus SHA-256", prepare(a.corpus, a.references, a.dest, a.bm25))
