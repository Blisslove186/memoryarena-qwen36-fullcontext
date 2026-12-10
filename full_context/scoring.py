"""Export complete frozen cohorts to the unmodified MAGE @1 reporting code."""

import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from .traces import atomic

DATASETS = {"shopping": "webshop", "travel": "travelplan", "search": "websearch",
            "math": "math", "physics": "phys"}


def save_usage(usage, filename):
    atomic(Path(filename), usage)


def reference_report(directory, domain, expected, results, finish_task, summarize_results):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    scored = passed = 0
    scorers = set()
    for chain, ids in expected.items():
        result = results.get(chain, {})
        scores = [result.get("outcomes", {}).get(i) for i in ids]
        scored += sum(s is not None for s in scores)
        passed += sum(s for s in scores if s is not None)
        if result.get("scorer"):
            scorers.add(result["scorer"])
        if None in scores:
            continue
        pairs = [result["answer_pairs"][i] for i in ids]
        # The actor has already finished, possibly in a different worker.
        # Supply its recorded usage to MAGE's native finalizer, including when
        # regenerating a report from disk without making any model requests.
        trace = SimpleNamespace(save_trace=partial(save_usage, result["actor_usage"]),
                                reset_trace=lambda: None)
        with TemporaryDirectory(dir=directory) as tmp:
            entry = finish_task(DATASETS[domain], int(chain), scores, pairs,
                                SimpleNamespace(judge_count=0), trace, tmp)
            for artifact in Path(tmp).iterdir():
                artifact.replace(directory / artifact.name)
        rows.append(
            f"{entry['task_id']}\t{json.dumps(entry['sub_scores'])}\t{int(entry['task_success'])}"
            f"\t{json.dumps(entry['answer_pairs'], ensure_ascii=False)}\n"
        )
    # Publish MAGE-compatible rows even during recovery. Only a full frozen
    # cohort can contribute a reported performance number.
    target = directory / "results.csv"
    pending = target.with_suffix(".pending")
    pending.write_bytes("".join(rows).encode("utf8"))
    pending.replace(target)
    metrics = {
        "expected_chains": len(expected), "resolved_chains": len(rows),
        "expected_subtasks": sum(map(len, expected.values())), "scored_subtasks": scored,
        "passed_subtasks": passed, "scorer": sorted(scorers), "PS_aggregation": "micro_subtasks",
        "SR": None, "PS": None, "mean_actor_tokens_per_chain": None,
    }
    if rows and len(rows) == len(expected):
        upstream = summarize_results(directory)[1]
        if upstream["total_tasks"] != len(rows) or upstream["token_tasks"] != len(rows):
            raise ValueError("MAGE result or token denominator differs from the frozen cohort")
        metrics.update(SR=upstream["SR"], PS=upstream["PS"],
                       successful_chains=upstream["passed_tasks"],
                       mean_actor_tokens_per_chain=upstream["avg_total_tokens"])
    return metrics
