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
from types import SimpleNamespace
from .actor_client import Context, WindowExhausted
from .adapters.mage_webshop_source import COMMENT_SHA256, COMMENT_URL, reference_file
from .manifest import DOMAINS, freeze
from .scoring import summarize
from .traces import atomic

STAGES = ("smoke", "validation", "formal")
PROTOCOL_VERSION = "mage-full-context-v3"
SEARCH_PROTOCOL = "MAGE BrowseCompPlusEnv hybrid + mage-match, frozen formal sample @1"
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
    module_name = {
        "shopping": "shopping_reference", "travel": "travel_mage",
        "search": "search_mage", "math": "reasoning_mage", "physics": "reasoning_mage",
    }[name]
    module = importlib.import_module("full_context.adapters." + module_name)
    if name in ("math", "physics"):
        return SimpleNamespace(**{
            entry: partial(getattr(module, entry), kind=name)
            for entry in ("catalog", "run", "score")
        })
    return module


def check_output_protocol(output, require_existing, manifest_sha256):
    receipt = output / "protocol.json"
    if receipt.is_file():
        saved = load(receipt)
        if saved.get("version") != PROTOCOL_VERSION or saved.get("shopping_protocol") != SHOPPING_PROTOCOL:
            raise RuntimeError(f"{output} uses a different experiment protocol")
        if saved.get("manifest_sha256") != manifest_sha256:
            raise RuntimeError(f"{output} uses a different frozen manifest")
    elif require_existing or any((output / stage).exists() for stage in STAGES):
        raise RuntimeError(f"missing v3 protocol receipt in {output}")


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
                    if "mage_outcomes" in judged:
                        judged["mage_outcomes"][k] = previous["mage_outcomes"][k]
        if "final_accuracy" in judged:
            judged["final_accuracy"] = outcomes[ids[-1]]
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
        "search_protocol": SEARCH_PROTOCOL,
        "shopping_protocol": SHOPPING_PROTOCOL["name"],
    }
    formal_tokens = [rows[name]["mean_actor_tokens_per_chain"] for name in ("math", "physics")]
    summary["formal_reasoning_sum_of_domain_mean_actor_tokens"] = (
        sum(formal_tokens) if None not in formal_tokens else None
    )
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
        setting = {
            "shopping": "MEMORYARENA_SHOP_PYTHON", "search": "MEMORYARENA_SEARCH_PYTHON",
        }.get(name)
        interpreter = os.getenv(setting) if setting else None
        if (
            interpreter
            and Path(interpreter).absolute() != Path(sys.executable).absolute()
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
                [interpreter, "-m", "full_context.domain_worker"],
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
    if mode == "qwen":
        from .search_comparison import write_comparison

        write_comparison(
            stage_dir,
            expected,
            "result.json",
            f"{score_name}.json",
            metadata=search.comparison_metadata(expected),
            scorers=("mage-match", "qwen"),
        )
        if failed:
            print(f"{stage}: optional Qwen score incomplete for chains {failed}", flush=True)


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
    manifest_sha256 = hashlib.sha256(opt.manifest.read_bytes()).hexdigest()
    out = opt.output
    out.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (out / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        check_output_protocol(out, require_existing=opt.mode != "sequence", manifest_sha256=manifest_sha256)
        if opt.mode == "report":
            for stage in [opt.stage] if opt.stage else STAGES:
                cohort(actual, stage, out)
            return
        if opt.mode == "rescore":
            for stage in [opt.stage] if opt.stage else STAGES:
                rescore_search(actual, stage, out, "qwen")
            return
        if os.getenv("MEMORYARENA_SEARCH_BACKEND", "mage-hybrid") != "mage-hybrid":
            raise SystemExit("frozen cohort uses the MAGE hybrid environment")
        if os.getenv("MEMORYARENA_SEARCH_SCORER", "mage-match") != "mage-match":
            raise SystemExit("primary Search scorer must be mage-match")
        server_meta = Path(
            os.getenv(
                "MEMORYARENA_SERVICE_RECEIPT",
                "/study/protocol/service-mage-full-context-v3.json",
            )
        )
        if not server_meta.is_file():
            raise SystemExit(f"missing verified service launch receipt {server_meta}")
        package = Path(__file__).resolve().parent
        reference_file()
        config = {
            "version": PROTOCOL_VERSION,
            "manifest_sha256": manifest_sha256,
            "actor": actual["actor"],
            "revision": actual["revision"],
            "context": 131072,
            "turn_output_cap": 65536,
            "workers": [1, 8, 8],
            "search_backend": "mage-hybrid",
            "primary_search_scorer": "mage-match",
            "search_rescore": "optional local Qwen on the saved @1 submissions",
            "shopping_protocol": SHOPPING_PROTOCOL,
            "server": load(server_meta),
            "search_runtime": load(Path(os.environ["MAGE_SEARCH_LIVE_RECEIPT"])),
            "cpu_preparation": load(opt.manifest.parent / "cpu-ready.json"),
            "source_files": {
                p.relative_to(package).as_posix(): hashlib.sha256(
                    p.read_bytes()
                ).hexdigest()
                for p in sorted(package.rglob("*.py"))
            },
        }
        artifact(out / "protocol.json", config)
        from .monitor import Monitor

        with Monitor(out / "resource-samples.jsonl"):
            for stage in STAGES:
                report = run_stage(actual, stage, out)
                if not check_gate(report):
                    # Retry infrastructure only; successful tasks already return immediately.
                    report = run_stage(actual, stage, out)
                if not check_gate(report):
                    raise SystemExit(
                        f"{stage}: unresolved infrastructure or judge coverage; inspect {out / stage}"
                    )
                if stage in ("smoke", "validation"):
                    from .verification import verify_stage

                    verify_stage(actual, stage, out)
        print(
            "All primary scores and frozen trajectories saved.",
            flush=True,
        )


if __name__ == "__main__":
    main()
