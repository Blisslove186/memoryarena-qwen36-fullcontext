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
from .actor_client import Context, RequestWindowRejected
from .failures import retryable_infrastructure
from .adapters.mage_webshop_source import COMMENT_SHA256, COMMENT_URL, reference_file
from .manifest import DOMAINS, freeze
from .scoring import reference_report
from .traces import atomic
from .webshop_exposure import write_stage_report

STAGES = ("smoke", "validation", "formal")
PROTOCOL_VERSION = "mage-full-context-reference-v5"
SEARCH_PROTOCOL = (
    "MAGE BrowseCompPlusEnv hybrid + mage-match @1, action thinking on, visible history only, "
    "static prompts omit Store instructions"
)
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
        raise RuntimeError(f"missing versioned protocol receipt in {output}")


@lru_cache(maxsize=1)
def upstream_reporting():
    path = Path(os.environ["MAGE_ROOT"]) / "benchmark" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("mage_frozen_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    parse_path = path.with_name("parse_results.py")
    parse_spec = importlib.util.spec_from_file_location("mage_frozen_parser", parse_path)
    parser = importlib.util.module_from_spec(parse_spec)
    parse_spec.loader.exec_module(parser)
    return module.finish_task, parser.summarize_results


def run_chain(mod, folder, tid, ids, cap):
    folder.mkdir(parents=True, exist_ok=True)
    score_file = folder / "result.json"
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
    status_file = folder / "attempt-status.json"
    status = load(status_file) if status_file.exists() else {}
    if status.get("status") == "blocked":
        return previous
    if status.get("status") == "running" and not (status["phase"] == "actor" and saved):
        # An interrupted process cannot tell us whether transport, a model
        # decision, or something else caused the exit. Preserve that attempt.
        atomic(status_file, {**status, "status": "blocked", "reason": "unconfirmed_interruption"})
        return previous
    attempt = folder / ("attempt-" + uuid.uuid4().hex)
    ctx = Context(attempt, ids, cap)
    state = {"chain_id": tid, "attempt": attempt.name, "phase": "score" if saved else "actor"}
    atomic(status_file, {**state, "status": "running"})
    try:
        if not saved:
            ctx.event("chain_start", chain_id=tid, expected=ids)
            mod.run(ctx, tid)
            if list(ctx.submissions) != ids:
                raise RuntimeError(
                    "adapter did not produce its frozen subtask sequence"
                )
            saved = {
                "chain_id": tid,
                "expected": ids,
                "submissions": ctx.submissions,
                "actor_usage": dict(ctx.actor_usage),
                "actor_attempt": attempt.name,
                "actor_tokens": ctx.totals["actor"],
            }
            atomic(actor_file, saved)
            saved_bytes = actor_file.read_bytes()
            state["phase"] = "score"
            atomic(status_file, {**state, "status": "running"})
        ctx.active = None
        ctx.source_directory = folder / saved["actor_attempt"]
        judged = mod.score(ctx, tid, saved["submissions"])
        outcomes = judged["outcomes"]
        if set(outcomes) != set(ids) or any(
            v not in (0, 1, None) for v in outcomes.values()
        ):
            raise RuntimeError("invalid scorer coverage or verdict")
        sources = {k: attempt.name for k, v in outcomes.items() if v is not None}
        if previous:
            for k, v in previous["outcomes"].items():
                if v is not None:
                    outcomes[k] = v
                    sources[k] = previous["verdict_attempts"][k]
                    if "answer_pairs" in judged and "answer_pairs" in previous:
                        judged["answer_pairs"][k] = previous["answer_pairs"][k]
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
            "actor_usage": saved["actor_usage"],
        }
        atomic(score_file, result)
        if None in outcomes.values():
            atomic(status_file, {**state, "status": "blocked", "reason": "unscored_without_confirmed_fault"})
        else:
            atomic(status_file, {**state, "status": "complete"})
        return result
    except Exception as error:
        retry = retryable_infrastructure(error)
        if retry:
            reason = "confirmed_infrastructure_error"
        elif isinstance(error, RequestWindowRejected):
            reason = "context_window_rejected"
        else:
            reason = "unclassified_or_configuration_error"
        failure = {**state, "status": "retryable" if retry else "blocked",
                   "reason": reason, "error_type": type(error).__name__, "detail": str(error)}
        atomic(status_file, failure)
        ctx.event("attempt_failure", **failure, traceback=traceback.format_exc())
        return previous


def cohort(manifest, stage, output):
    rows, result_map = {}, {}
    for domain, definition in manifest["domains"].items():
        ids = {i: definition["catalog"][i] for i in definition[stage]}
        base = output / stage / domain
        result_map[domain] = {
            i: load(base / i / "result.json")
            for i in ids
            if (base / i / "result.json").exists()
        }
        rows[domain] = reference_report(
            base / "mage-metrics", domain, ids, result_map[domain], *upstream_reporting()
        )
        if domain == "shopping":
            write_stage_report(base, ids)
    atomic(output / stage / "result-metrics.json", rows)
    summary = {
        "stage": stage,
        "expected_chains": sum(r["expected_chains"] for r in rows.values()),
        "scored_subtasks": sum(r["scored_subtasks"] for r in rows.values()),
        "expected_subtasks": sum(r["expected_subtasks"] for r in rows.values()),
        "search_protocol": SEARCH_PROTOCOL,
        "shopping_protocol": SHOPPING_PROTOCOL["name"],
    }
    formal_tokens = [rows[name]["mean_actor_tokens_per_chain"] for name in ("math", "physics")]
    summary["formal_reasoning_sum_of_domain_mean_actor_tokens"] = (
        sum(formal_tokens) if None not in formal_tokens else None
    )
    atomic(output / stage / "result-summary.json", summary)
    return rows


def check_gate(report):
    return all(
        r["expected_chains"] == r["resolved_chains"]
        and r["expected_subtasks"] == r["scored_subtasks"]
        for r in report.values()
    )


def run_domain(de, stage, output, name):
    mod = adapter(name)
    catalog = mod.catalog()
    if catalog != de["catalog"]:
        raise RuntimeError(
            f"{name} actual task IDs or ordering differ from frozen input"
        )
    ids = de[stage]
    workers = 1 if stage == "smoke" else 8
    # Each worker has a private chain Context, even when a thread is reused.
    pending = list(ids)
    while pending:
        failed = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = {
                pool.submit(run_chain, mod, output / stage / name / tid,
                            tid, catalog[tid], de["step_limit"]): tid
                for tid in pending
            }
            for job in concurrent.futures.as_completed(jobs):
                result = job.result()
                if result is None or None in result["outcomes"].values():
                    tid = jobs[job]
                    status = load(output / stage / name / tid / "attempt-status.json")
                    if status["status"] == "retryable":
                        failed.append(tid)
                    else:
                        print(f"{stage}/{name}/{tid}: blocked ({status['reason']})", flush=True)
        pending = failed
        if pending:
            print(f"{stage}/{name}: retrying confirmed infrastructure failures {sorted(pending)}", flush=True)


def run_stage(manifest, stage, output):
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
            )
            subprocess.run(
                [interpreter, "-m", "full_context.domain_worker"],
                input=json.dumps(request),
                text=True,
                check=True,
            )
        else:
            run_domain(domain, stage, output, name)
    return cohort(manifest, stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["freeze", "sequence", "report"])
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
        if os.getenv("MEMORYARENA_SEARCH_BACKEND", "mage-hybrid") != "mage-hybrid":
            raise SystemExit("frozen cohort uses the MAGE hybrid environment")
        if os.getenv("MEMORYARENA_SEARCH_SCORER", "mage-match") != "mage-match":
            raise SystemExit("primary Search scorer must be mage-match")
        server_meta = Path(
            os.getenv(
                "MEMORYARENA_SERVICE_RECEIPT",
                "/study/protocol/service-mage-full-context-reference-v5.json",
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
            "retry_policy": "model format errors consume actor steps; retry only confirmed infrastructure failures",
            "shopping_exposure": "offline source-to-request audit of native verdicts delivered to the actor",
            "search_protocol": SEARCH_PROTOCOL,
            "formal_actor_background": "current dataset step, prior background retained in its original trace",
            "search_backend": "mage-hybrid",
            "primary_search_scorer": "mage-match",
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
                    raise SystemExit(
                        f"{stage}: incomplete coverage; inspect chain attempt-status.json files under {out / stage}"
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
