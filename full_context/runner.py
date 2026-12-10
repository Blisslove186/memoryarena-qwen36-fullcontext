"""MAGE benchmark/evaluate.py's domain dispatch and worker loop, for frozen @1 chains."""

import argparse
import concurrent.futures
import hashlib
import importlib
import importlib.util
from functools import lru_cache, partial
import json
import os
import subprocess
import sys
import traceback
import uuid
from pathlib import Path
from .actor_client import Context, WindowExhausted
from .adapters.mage_webshop_source import COMMENT_SHA256, COMMENT_URL, reference_file
from .manifest import DOMAINS, freeze
from .scoring import summarize
from .traces import atomic

STAGES = ("smoke", "validation", "formal")
SHOPPING_PROTOCOL = {
    "name": "mage-webshop-full-context-v2",
    "source": COMMENT_URL,
    "source_sha256": COMMENT_SHA256,
    "history": "MAGE BaseAgent current action chain and all earlier subtask traces",
    "score": "MAGE WebShop environment reward >= 1",
    "PS_aggregation": "micro_subtasks",
    "sample_attempts": 1,
}


def load(path):
    return json.loads(path.read_bytes())


def artifact(path, value):
    if path.exists():
        if load(path) != value:
            raise RuntimeError(f"protocol changed relative to {path}")
    else:
        atomic(path, value)


def adapter(name):
    return importlib.import_module(
        "full_context.adapters."
        + ("shopping_reference" if name == "shopping" else name)
    )


def check_output_protocol(output, require_existing):
    receipt = output / "protocol.json"
    if receipt.is_file():
        if load(receipt).get("shopping_protocol") != SHOPPING_PROTOCOL:
            raise RuntimeError(f"{output} uses a different Shopping protocol")
    elif require_existing or any((output / stage).exists() for stage in STAGES):
        raise RuntimeError(f"missing v2 protocol receipt in {output}")


@lru_cache(maxsize=1)
def upstream_chain_metric():
    path = Path(os.environ["MAGE_ROOT"]) / "benchmark" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("mage_frozen_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.task_success


def run_chain(
    mod, folder, tid, ids, cap, *, score_only=False, score_name="result", scoring=None
):
    folder.mkdir(parents=True, exist_ok=True)
    score_file = folder / (score_name + ".json")
    previous = load(score_file) if score_file.exists() else None
    actor_file = folder / "submissions.json"
    saved_bytes = actor_file.read_bytes() if actor_file.exists() else None
    saved = json.loads(saved_bytes) if saved_bytes is not None else None
    if saved is not None and (saved["chain_id"] != tid or saved["expected"] != ids):
        raise RuntimeError(f"saved submissions differ from frozen chain {tid}")
    if previous:
        if not saved or previous["actor_attempt"] != saved["actor_attempt"]:
            raise RuntimeError(f"score belongs to a different actor attempt for {tid}")
        if (
            previous.get("submissions_sha256")
            and previous["submissions_sha256"]
            != hashlib.sha256(saved_bytes).hexdigest()
        ):
            raise RuntimeError(f"scored submissions changed for {tid}")
        if None not in previous["outcomes"].values():
            return previous
    if score_only and not saved:
        return None
    attempt = folder / ("attempt-" + uuid.uuid4().hex)
    ctx = Context(attempt, ids, cap)
    try:
        if not saved:
            ctx.event("chain_start", chain_id=tid, expected=ids)
            try:
                mod.run(ctx, tid)
            except WindowExhausted:
                for subid in ids[len(ctx.submissions) :]:
                    ctx.forced_zero.add(subid)
                    ctx.submissions[subid] = None
                    ctx.event("skipped_window", active_subtask=subid, sub_id=subid)
            if list(ctx.submissions) != ids:
                raise RuntimeError(
                    "adapter did not produce its frozen subtask sequence"
                )
            saved = {
                "chain_id": tid,
                "expected": ids,
                "submissions": ctx.submissions,
                "window_zero": sorted(ctx.forced_zero),
                "actor_attempt": attempt.name,
                "actor_tokens": ctx.totals["actor"],
            }
            atomic(actor_file, saved)
            saved_bytes = actor_file.read_bytes()
        ctx.active = None
        ctx.forced_zero = set(saved["window_zero"])
        ctx.source_directory = folder / saved["actor_attempt"]
        judged = (scoring or mod.score)(ctx, tid, saved["submissions"])
        outcomes = judged["outcomes"]
        if set(outcomes) != set(ids) or any(
            v not in (0, 1, None) for v in outcomes.values()
        ):
            raise RuntimeError("invalid scorer coverage or verdict")
        if any(outcomes[k] != 0 for k in ctx.forced_zero):
            raise RuntimeError("scorer lost mandated window zeros")
        sources = {k: attempt.name for k, v in outcomes.items() if v is not None}
        if previous:
            for k, v in previous["outcomes"].items():
                if v is not None:
                    outcomes[k] = v
                    sources[k] = previous["verdict_attempts"][k]
        result = {
            **judged,
            "chain_id": tid,
            "actor_attempt": saved["actor_attempt"],
            "submissions_sha256": hashlib.sha256(saved_bytes).hexdigest(),
            "score_attempt": attempt.name,
            "verdict_attempts": sources,
            "actor_tokens": saved["actor_tokens"],
            "judge_tokens": ctx.totals["judge"]
            + (previous or {}).get("judge_tokens", 0),
            "window_zero": saved["window_zero"],
        }
        atomic(score_file, result)
        return result
    except Exception:
        ctx.event("infrastructure_error", detail=traceback.format_exc())
        return None


def cohort(manifest, stage, output, score_name="result"):
    rows, result_map = {}, {}
    for domain, definition in manifest["domains"].items():
        ids = {i: definition["catalog"][i] for i in definition[stage]}
        base = output / stage / domain
        result_map[domain] = {
            i: load(base / i / (score_name + ".json"))
            for i in ids
            if (base / i / (score_name + ".json")).exists()
        }
        rows[domain] = summarize(
            domain, ids, result_map[domain], upstream_chain_metric()
        )
    atomic(output / stage / (score_name + "-metrics.json"), rows)
    rates = [r["SR"] for r in rows.values()]
    summary = {
        "stage": stage,
        "expected_chains": sum(r["expected_chains"] for r in rows.values()),
        "scored_subtasks": sum(r["scored_subtasks"] for r in rows.values()),
        "expected_subtasks": sum(r["expected_subtasks"] for r in rows.values()),
        "all_task_avg_SR_equal_weight_domains": (
            sum(rates) / len(rates) if None not in rates else None
        ),
        "search_protocol": "local BM25 + local Qwen judge",
        "shopping_protocol": SHOPPING_PROTOCOL["name"],
    }
    atomic(output / stage / (score_name + "-summary.json"), summary)
    return rows


def check_gate(report):
    return all(
        r["expected_chains"] == r["resolved_chains"]
        and r["expected_subtasks"] == r["scored_subtasks"]
        for r in report.values()
    )


def run_domain(de, stage, output, name, score_only=False, score_name="result"):
    mod = adapter(name)
    catalog = mod.catalog()
    if catalog != de["catalog"]:
        raise RuntimeError(
            f"{name} actual task IDs or ordering differ from frozen input"
        )
    ids = de[stage]
    workers = 1 if stage == "smoke" else 8
    # Each worker has a private chain Context, even when a thread is reused.
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(
                run_chain,
                mod,
                output / stage / name / i,
                i,
                catalog[i],
                de["step_limit"],
                score_only=score_only,
                score_name=score_name,
            ): i
            for i in ids
        }
        for job in concurrent.futures.as_completed(jobs):
            if job.result() is None:
                print(
                    f"{stage}/{name}/{jobs[job]} incomplete; see retained attempts",
                    flush=True,
                )


def run_stage(manifest, stage, output, score_only=False, score_name="result"):
    for name in DOMAINS:
        domain = manifest["domains"][name]
        shop_python = os.getenv("MEMORYARENA_SHOP_PYTHON")
        if (
            name == "shopping"
            and shop_python
            and Path(shop_python).absolute() != Path(sys.executable).absolute()
        ):
            request = dict(
                de=domain,
                stage=stage,
                output=str(output),
                name=name,
                score_only=score_only,
                score_name=score_name,
            )
            subprocess.run(
                [shop_python, "-m", "full_context.domain_worker"],
                input=json.dumps(request),
                text=True,
                check=True,
            )
        else:
            run_domain(domain, stage, output, name, score_only, score_name)
    return cohort(manifest, stage, output, score_name)


def rescore_search(manifest, stage, output, mode):
    domain = manifest["domains"]["search"]
    expected = {tid: domain["catalog"][tid] for tid in domain[stage]}
    search = adapter("search")
    score_name = "score-" + mode
    stage_dir = output / stage
    results = {}
    failed = []
    for tid, ids in expected.items():
        folder = stage_dir / "search" / tid
        if not (folder / "submissions.json").is_file():
            continue
        result = run_chain(
            search,
            folder,
            tid,
            ids,
            domain["step_limit"],
            score_only=True,
            score_name=score_name,
            scoring=partial(search.score, mode=mode),
        )
        if result is not None:
            if result["scorer"] != mode:
                raise RuntimeError(f"unexpected Search scorer for {stage}/{tid}")
            results[tid] = result
        if result is None or None in result["outcomes"].values():
            failed.append(tid)
    atomic(
        stage_dir / f"search-{mode}-metrics.json",
        summarize("search", expected, results),
    )
    if mode == "mage-match":
        from .search_comparison import write_comparison

        write_comparison(
            stage_dir,
            expected,
            "result.json",
            f"{score_name}.json",
            metadata=search.comparison_metadata(expected),
        )
        if failed:
            raise RuntimeError(
                f"{stage}: incomplete mage-match scores for chains {failed}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "sequence", "report", "rescore"])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=STAGES)
    opt = parser.parse_args()
    actual = freeze()
    if opt.mode == "freeze":
        artifact(opt.manifest, actual)
        print(opt.manifest)
        return
    if not opt.output or load(opt.manifest) != actual:
        raise SystemExit("provide --output and the matching frozen manifest")
    if opt.mode == "sequence" and opt.stage:
        raise SystemExit("sequence always follows smoke, validation, formal")
    out = opt.output
    out.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_output_protocol(out, require_existing=opt.mode != "sequence")
        if opt.mode == "report":
            for stage in [opt.stage] if opt.stage else STAGES:
                cohort(actual, stage, out)
            return
        if os.getenv("MEMORYARENA_SEARCH_BACKEND", "bm25") != "bm25":
            raise SystemExit("frozen cohort uses BM25")
        if (
            opt.mode == "rescore"
            and os.getenv("MEMORYARENA_SEARCH_SCORER") == "mage-match"
        ):
            for stage in [opt.stage] if opt.stage else STAGES:
                rescore_search(actual, stage, out, "mage-match")
            return
        server_meta = Path(
            os.getenv(
                "MEMORYARENA_SERVICE_RECEIPT",
                "/study/protocol/service-mage-webshop-v2.json",
            )
        )
        if not server_meta.is_file():
            raise SystemExit(f"missing verified service launch receipt {server_meta}")
        package = Path(__file__).resolve().parent
        search_data = Path(os.environ["MEMORYARENA_SEARCH_DIR"])
        reference_file()
        config = {
            "manifest_sha256": hashlib.sha256(opt.manifest.read_bytes()).hexdigest(),
            "actor": actual["actor"],
            "revision": actual["revision"],
            "context": 131072,
            "turn_output_cap": 65536,
            "workers": [1, 8, 8],
            "search_backend": "bm25",
            "primary_search_scorer": "qwen",
            "search_rescore": "mage-match on the saved @1 submissions",
            "shopping_protocol": SHOPPING_PROTOCOL,
            "server": load(server_meta),
            "cpu_preparation": load(opt.manifest.parent / "cpu-ready.json"),
            "source_files": {
                p.relative_to(package).as_posix(): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in sorted(package.rglob("*.py"))
            },
            "search_corpus_sha256": (search_data / "corpus.sha256").read_text().strip(),
            "search_reference_sha256": hashlib.sha256(
                (search_data / "references.jsonl").read_bytes()
            ).hexdigest(),
        }
        artifact(out / "protocol.json", config)
        if opt.mode == "rescore":
            score_name = os.getenv("MEMORYARENA_SEARCH_SCORER", "qwen")
            if score_name != "qwen":
                raise SystemExit("unknown local scorer")
            for stage in [opt.stage] if opt.stage else STAGES:
                rescore_search(actual, stage, out, "qwen")
            return
        if os.getenv("MEMORYARENA_SEARCH_SCORER", "qwen") != "qwen":
            raise SystemExit("primary search scorer must be qwen")
        from .monitor import Monitor

        with Monitor(out / "resource-samples.jsonl"):
            for stage in STAGES:
                report = run_stage(actual, stage, out)
                if not check_gate(report):
                    # Retry infrastructure only; successful tasks already return immediately.
                    report = run_stage(actual, stage, out)
                rescore_search(actual, stage, out, "mage-match")
                if not check_gate(report):
                    raise SystemExit(
                        f"{stage}: unresolved infrastructure or judge coverage; inspect {out / stage}"
                    )
                if stage in ("smoke", "validation"):
                    from .verification import verify_stage

                    verify_stage(actual, stage, out)
        print(
            "All primary scores, Search comparisons and frozen trajectories saved.",
            flush=True,
        )


if __name__ == "__main__":
    main()
