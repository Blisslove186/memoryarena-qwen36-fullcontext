"""Verify the frozen, native AppWorld full585 collection before GPU handoff."""

import hashlib
import json
from pathlib import Path
import re
from statistics import mean


SPLITS = {"normal": (168, 54, 4), "challenge": (417, 126, 9)}
REVISION = "6a9e13bd6fc8f0983b9b99948120bc37f49c13e9"
NATIVE_FILES = {"logs/environment_io.md", "logs/api_calls.jsonl", "version/code.txt", "version/data.txt"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(4 * 1024**2), b""):
            result.update(block)
    return result.hexdigest()


def validate_file(path, record, *, absolute=True):
    if absolute:
        require(str(path) == record["path"], f"Wrong recorded file path: {path}")
    require(path.is_file() and path.stat().st_size == record["bytes"] and
            re.fullmatch("[a-f0-9]{64}", record["sha256"]), f"Missing or changed collection artifact: {path}")


def verify_split(path, record, ids, max_steps):
    """Recompute the native metrics and validate all raw steps, one split at a time."""
    validate_file(path, record)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == record["sha256"], f"Trajectory checksum mismatch: {path}")
    rows = json.loads(raw)
    del raw
    require(all([r["task_id"] for r in rows[k]] == ids for k in ("cells", "statuses")),
            f"Missing, duplicate or unexpected official ID in {path}")
    outcomes = {}
    for task, cell, status in zip(ids, rows["cells"], rows["statuses"]):
        steps, trace = status["steps"], status["trajectory"]
        require(cell["infra_error"] is False and status["infra_error"] is False and cell["scored"] is True
                and type(cell["reward"]) in (int, float) and cell["reward"] in (0, 1)
                and type(status["completed"]) is bool and cell["completed"] == status["completed"]
                and type(steps) is int and 0 <= steps <= max_steps and cell["steps"] == steps
                and isinstance(status["finished_at"], str) and isinstance(status["instruction"], str)
                and isinstance(trace, list) and 0 <= steps - len(trace) <= 1
                and (steps == len(trace) or status.get("error")), f"Incomplete score or trajectory: {task}")
        for number, entry in enumerate(trace, 1):
            require(entry["step"] == number and all(isinstance(entry[k], str) for k in ("raw_text", "code", "output"))
                    and all(isinstance(entry[k], dict) for k in ("usage", "metadata")),
                    f"Missing raw observation or model output: {task}/{number}")
        outcomes[task] = (int(cell["reward"]), steps, status["completed"])
    groups = {}
    for task, (reward, _, _) in outcomes.items():
        scenario, variant = task.rsplit("_", 1)
        groups.setdefault(scenario, {})[variant] = reward
    require(all(set(group) == {"1", "2", "3"} for group in groups.values()), "Incomplete scenario")

    def rate(passed, count):
        return dict(success=passed, scored=count, total=count, percent=round(100 * passed / count, 1))

    return dict(tgc=rate(sum(val[0] for val in outcomes.values()), len(ids)),
                sgc=rate(sum(all(group.values()) for group in groups.values()), len(groups)),
                mean_steps=round(mean(val[1] for val in outcomes.values()), 2), steps_observed=len(ids))


def verify_batch(root, job, source, model):
    name, ids = job["name"], job["task_ids"]
    accepted = read(root / name / "accepted.json")
    attempt_name = accepted["attempt"]
    require(re.fullmatch(r"(?:timeout-scored-)?attempt-[a-f0-9]{12}", attempt_name) and
            accepted["task_ids"] == ids, f"Invalid accepted attempt: {name}")
    attempt = root / name / attempt_name
    require(attempt.resolve() == attempt and source["stage_path"] == str(attempt) and
            source["split"] == job["split"] and source["scored_tasks"] == len(ids),
            f"Batch reference differs from frozen roster: {name}")
    files = source["files"]
    require({"complete.json", "trial1/runner_output.json", "trial1/runner_config.json",
             "trial1/trial.json", "evaluation.json"} <= set(files), f"Missing raw batch files: {name}")
    for rel, item in files.items():
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts, f"Invalid batch file: {rel}")
        validate_file(attempt / rel, item)
    if "timeout_policy" in source:
        original = source["timeout_policy"]["original_runner_output"]
        path = Path(original["path"])
        path.resolve().relative_to(attempt.parent)
        validate_file(path, original)
    done = read(attempt / "complete.json")
    cfg = read(attempt / "trial1/runner_config.json")
    require(done["stage"] == job["stage"] and done["scored_tasks"] == len(ids) and
            cfg["task_ids"] == ids and cfg["model"] == model and cfg["dataset"] == job["split"] and
            Path(cfg["appworld_root"]) == root / "world", f"Invalid native batch settings: {name}")
    native = source["appworld_native"]
    directory = root / "world/experiments/outputs" / cfg["experiment_name"]
    directory.resolve().relative_to(root / "world/experiments/outputs")
    require(str(directory) == native["path"] and set(native["tasks"]) == set(ids), f"Missing native IDs: {name}")
    for task, result in native["tasks"].items():
        base = directory / "tasks" / task
        require(str(base) == result["path"], f"Misplaced raw trace: {task}")
        names = set()
        for item in result["files"]:
            rel = Path(item["path"])
            require(not rel.is_absolute() and ".." not in rel.parts and rel.as_posix() not in names,
                    f"Invalid native file: {task}/{rel}")
            names.add(rel.as_posix())
            validate_file(base / rel, item, absolute=False)
        require(NATIVE_FILES <= names and any(x.startswith("dbs/") for x in names),
                f"Missing native environment state: {task}")


def verify_collection(root, plan_sha):
    planfile, final = root / "plan.json", root / "results.json"
    require(digest(planfile) == plan_sha, "Predecessor plan changed after arming")
    plan, result = read(planfile), read(final)
    require(plan["cohort"] == result["cohort"] == "full585" and result["status"] == "complete"
            and plan["model"] == result["model"] == "Qwen/Qwen3.6-27B"
            and plan["model_revision"] == result["model_revision"] == REVISION
            and plan["scorer"] == result["scoring"] == "AppWorld native" and plan["paper_harness"] == "Initial"
            and plan["trials"] == result["trials"] == 1
            and (result["reused_tasks"], result["new_tasks"], result["scored_tasks"]) == (180, 405, 585),
            "Wrong AppWorld cohort, model or score coverage")
    validate_file(planfile, result["plan"])
    require(result["plan"]["sha256"] == plan_sha, "Collector references another plan")
    require(set(result["stages"]) == set(SPLITS) == set(plan["official_task_ids"]), "Missing split")
    archive = root.parent / "full180"
    for key in ("plan", "results"):
        path = archive / (key + ".json")
        validate_file(path, plan["archive"][key])
        require(digest(path) == plan["archive"][key]["sha256"], f"Archive {key} changed")
    old = read(archive / "plan.json")
    seen, stages = set(), {}
    for stage, (total, reused, batches) in SPLITS.items():
        aggregate = result["stages"][stage]
        ids = plan["official_task_ids"][stage]
        require(len(ids) == len(set(ids)) == total and not seen.intersection(ids) and
                all(re.fullmatch(r"[a-zA-Z0-9-]+_[123]", t) for t in ids), f"Wrong official {stage} roster")
        seen.update(ids)
        prior = [j for j in old["batches"] if j["stage"] == stage]
        new = [j for j in plan["batches"] if j["stage"] == stage]
        require({j["name"] for j in prior} == {"initial-" + stage, "delta-" + stage} and
                {j["name"] for j in new} == {f"remaining-{stage}-{n:02d}" for n in range(1, batches + 1)} and
                len(prior) == 2 and len(new) == batches and sum(len(j["task_ids"]) for j in prior) == reused,
                f"Absent or unexpected accepted batches: {stage}")
        all_ids = [tid for job in prior + new for tid in job["task_ids"]]
        require(len(all_ids) == total and set(all_ids) == set(ids) and
                set(aggregate["batches"]) == {j["name"] for j in prior + new}, f"Batch coverage differs: {stage}")
        for source, jobs in ((archive, prior), (root, new)):
            for job in jobs:
                verify_batch(source, job, aggregate["batches"][job["name"]], plan["model"])
        path = root / (stage + "-trajectories.json")
        require(aggregate["split"] == "test_" + stage and aggregate["trajectories"] == str(path),
                f"Wrong aggregate location: {stage}")
        record = aggregate["trajectories_file"]
        metrics = verify_split(path, record, ids, plan["expected_settings"]["max_steps"])
        require(all(aggregate[k] == v for k, v in metrics.items()), f"Paper metrics differ: {stage}")
        stages[stage] = dict(tasks=total, sha256=record["sha256"], **metrics)
    return dict(cohort="full585", total=585, results_sha256=digest(final), plan_sha256=plan_sha, stages=stages)
