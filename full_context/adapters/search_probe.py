"""No model generation: verify frozen final references, search and read a real document."""

import argparse
import json

from .search import data_dir, handler, key, references
from .reasoning import load_rows


def verify(query):
    rows = load_rows("progressive_search", 221)
    refs = references()
    unmatched = [
        cid for cid, row in rows.items() if key(row["questions"][-1]) not in refs
    ]
    if unmatched:
        raise ValueError(
            f"Missing canonical final query references in {len(unmatched)} chains: {unmatched}"
        )
    tool = handler()
    docs = json.loads(tool.execute_tool("search", {"query": query}))
    if not docs:
        raise RuntimeError("Empty retrieval for fixed probe")
    first = docs[0]
    full = json.loads(tool.execute_tool("get_document", {"docid": first["docid"]}))
    if (
        full.get("docid") != first["docid"]
        or not full.get("text")
        or not first.get("snippet")
    ):
        raise RuntimeError("Document read and retrieval ID do not match")
    ids = tool.tokenizer.encode(full["text"], add_special_tokens=False)
    expected = (
        tool.tokenizer.decode(ids[:512], skip_special_tokens=True)
        if len(ids) > 512
        else full["text"]
    )
    if first["snippet"] != expected:
        raise RuntimeError(
            "Returned snippet differs from the full document under the official tokenizer"
        )
    return {
        "canonical_references_matched": len(rows),
        "registered_tools": [
            t["function"]["name"] for t in tool.get_tool_definitions()
        ],
        "query": query,
        "returned_ids": [d["docid"] for d in docs],
        "read_id": full["docid"],
        "full_doc_tokens": len(ids),
        "snippet_reproduced": True,
        "corpus_sha256": (data_dir() / "corpus.sha256").read_text().strip(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--query", default="university research")
    args = p.parse_args()
    print(json.dumps(verify(args.query)))
