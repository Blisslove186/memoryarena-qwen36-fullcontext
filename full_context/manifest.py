"""Freeze a uniform 10% sample within each domain."""

import hashlib
import json
import os
import random
from pathlib import Path

SEED = "20261207"
FORMAL_FRACTION = 0.10
# (official data directory, total chains, step cap, first native step)
DOMAINS = {
    "shopping": ("bundled_shopping", 150, 60, 1),
    "travel": ("group_travel_planner", 270, 40, 1),
    "search": ("progressive_search", 221, 30, 0),
    "math": ("formal_reasoning_math", 40, 30, 0),
    "physics": ("formal_reasoning_phys", 20, 30, 0),
}
MODEL = "Qwen/Qwen3.6-27B"
REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
SOURCES = {
    "MAGE": "868e36bd3bdb378250f2f7457af5960193c9598c",
    "MemoryArena": "6cd9de14b71915e39ac742a20dc33785e14b6aab",
    "tasks": "da1a37c8b19280e18627ca01cf368195a5e1d92e",
}


def freeze():
    root = Path(os.environ["MEMORYARENA_TASKS_DIR"])
    manifest = {
        "schema": 2,
        "sources": SOURCES,
        "actor": MODEL,
        "revision": REVISION,
        "sampling": (
            "numeric ascending IDs; Python Random(seed string, version=2); in each domain sample "
            "round(total * formal_fraction) chains uniformly without replacement, then sample three "
            "engineering chains from the remaining IDs"
        ),
        "formal_fraction": FORMAL_FRACTION,
        "domains": {},
    }
    for domain, (folder, total, cap, first) in DOMAINS.items():
        raw = (root / folder / "data.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        by_id = {str(row["id"]): row for row in rows}
        if len(rows) != total or len(by_id) != total:
            raise ValueError(f"{domain}: missing or duplicate task IDs")
        ids = sorted(by_id, key=int)
        seed = f"{SEED}:{domain}"
        rng = random.Random(seed)
        formal = rng.sample(ids, round(total * FORMAL_FRACTION))
        selected = set(formal)
        engineering = rng.sample([tid for tid in ids if tid not in selected], 3)
        sub_ids = {}
        for tid in ids:
            questions = by_id[tid]["questions"]
            if not questions or len(questions) != len(by_id[tid]["answers"]):
                raise ValueError(f"{domain}/{tid}: invalid task sequence")
            sub_ids[tid] = [str(i) for i in range(first, first + len(questions))]
        manifest["domains"][domain] = dict(
            seed=seed,
            source_sha256=hashlib.sha256(raw).hexdigest(),
            step_limit=cap,
            catalog=sub_ids,
            formal=formal,
            smoke=engineering[:1],
            validation=engineering[1:],
        )
    return manifest
