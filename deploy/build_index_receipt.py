"""Verify the size and corpus identity of the local BM25 database, on CPU."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3

root = Path(os.environ["MEMORYARENA_SEARCH_DIR"])
index = root / "corpus-fts5.sqlite"
expected = (root / "corpus.sha256").read_text().strip()
with sqlite3.connect(index.as_uri() + "?mode=ro", uri=True) as con:
    documents, = con.execute("SELECT COUNT(*) FROM docs").fetchone()
    digest, = con.execute("SELECT value FROM metadata WHERE key='sha256'").fetchone()
if documents != 100195 or digest != expected:
    raise RuntimeError(f"Incompatible retrieval index: {documents} documents, {digest}")
with index.open("rb") as stream:
    index_sha = hashlib.file_digest(stream, "sha256").hexdigest()
record = {"documents": documents, "index_bytes": index.stat().st_size,
          "corpus_sha256": digest, "index_sha256": index_sha}
Path("/study/protocol/bm25-index.json").write_text(json.dumps(record, indent=2) + "\n")
