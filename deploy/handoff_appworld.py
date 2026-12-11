"""Wait for the native full585 collection and the approved GPUs, then launch once."""

import argparse
from contextlib import ExitStack, contextmanager, redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from handoff_collection import digest, read, require, verify_collection


BUSY_EXIT = 75
FILE_POLL_SECONDS = 0.2
BUSY_POLL_SECONDS = 5


def atomic(path, data):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as output:
        json.dump(data, output, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(tmp, path)
    if os.name == "posix":
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


@contextmanager
def lockfile(path, exclusive=False):
    import fcntl
    with path.open("a" if exclusive else "rb") as fd:
        fcntl.flock(fd, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        yield


def status(directory, state, **fields):
    path = directory / "status.json"
    previous = read(path) if path.exists() else {}
    # The polling process leaves a heartbeat through its locked file and PID.
    # Avoid rewriting the same status while waiting overnight.
    data = dict(state=state, pid=os.getpid(), **fields)
    if data != {k: v for k, v in previous.items() if k != "updated_utc"}:
        atomic(path, dict(updated_utc=datetime.now(timezone.utc).isoformat(), **data))


def producer_complete(root):
    """Both native producer locks are held shared by the caller during this check."""
    q, p = read(root / "queue-status.json"), read(root / "progress.json")
    if q["state"] != "complete" or p["state"] != "complete":
        return False
    require(q["result"] == str(root / "results.json") and p["active_batch"] is None and
            p["official_total"] == 585 and p["new_total"] == 405 and
            p["archived"] == {"normal": 54, "challenge": 126} and
            p["new_tasks"] == {"normal": 114, "challenge": 291},
            "Inconsistent AppWorld completion receipts")
    return True


def docker_rows():
    from launch import docker
    rows = docker("ps", "-a", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}")
    return [line.split("\t", 1) for line in rows.splitlines()]


def preverify(config):
    from launch import preverify_for_handoff
    return preverify_for_handoff(config)


def launch_once(directory, config, proof):
    from launch import launch_handoff
    # The in-process proof cannot be restored from a file. The launcher still
    # checks the live allocation before and after locking and before Docker start.
    with (directory / "memoryarena-launch.log").open("a", encoding="utf-8", buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                return launch_handoff(config, proof)
            except Exception:
                traceback.print_exc()
                raise


def prior_memoryarena_launch(study, config):
    embedding_tp = len(config["indices"]) - 2
    profile = f"mage-full-context-reference-v5-embedtp{embedding_tp}"
    if ((study / "protocol" / f"service-{profile}.json").is_file()
            or (study / "runs" / profile / "protocol.json").is_file()):
        return True
    for path in (study / "logs").glob("*-hardware.json"):
        record = read(path)
        if record.get("protocol_profile"):
            if record["protocol_profile"] == profile:
                return True
        # The original embedtp2 launcher did not label hardware.json, but it
        # already used this same result directory. Old single-card launches
        # used an unsuffixed directory and are a different protocol profile.
        elif embedding_tp == 2 and record.get("tp") == record.get("embedding_tp") == 2:
            return True
    return False


def pin_config(directory, config, replace_waiting):
    """Called with the exclusive watcher.lock after the old supervisor has exited."""
    pinned = directory / "config.json"
    if not pinned.is_file():
        atomic(pinned, config)
        return
    previous = read(pinned)
    if previous == config:
        return
    require(replace_waiting, "Previous handoff has a different frozen configuration")
    for key in ("study", "predecessor", "prior_name", "plan_sha256", "lock_directory"):
        require(previous[key] == config[key], f"Cannot migrate a different predecessor or study: {key}")
    require(not any((directory / name).exists() for name in ("launch-intent.json", "completed.json")),
            "Previous launch may have started; keep the existing intent and outputs")
    old_state = read(directory / "status.json")
    require(old_state["state"] in ("checking_predecessor", "preverifying_launch", "waiting_for_appworld", "waiting_for_appworld_release",
                                    "waiting_for_docker_telemetry", "verifying_appworld_raw_trajectories",
                                    "waiting_for_all_four_idle", "waiting_for_idle_gpus"),
            "Previous watcher did not stop in a pre-launch state")
    study = Path(config["study"])
    require(not any(prior_memoryarena_launch(study, candidate) for candidate in (previous, config)),
            "Existing launch evidence for the previous or next output profile; manual reconciliation required")
    identity = hashlib.sha256(json.dumps([previous, config], sort_keys=True).encode()).hexdigest()[:20]
    archive = directory / f"migration-{identity}.json"
    if not archive.exists():
        atomic(archive, {"previous_config": previous, "previous_status": old_state, "next_config": config})
    atomic(pinned, config)


def collection_stamp(root):
    """Identify the atomically published inputs without rereading the trajectories."""
    names = ("plan.json", "results.json", "normal-trajectories.json", "challenge-trajectories.json")
    return tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                 for s in ((root / name).stat() for name in names))


def check_collection(root, directory, plan_sha, collect):
    status(directory, "verifying_appworld_raw_trajectories")
    before = collection_stamp(root)
    verified = collect(root, plan_sha)
    require(collection_stamp(root) == before, "AppWorld collection changed while it was being verified")
    atomic(directory / "appworld-verified.json", verified)
    return before, verified


def wait(config, directory, *, interval=FILE_POLL_SECONDS, telemetry=docker_rows, prepare=preverify,
         launch=launch_once, collect=verify_collection, pause=time.sleep):
    predecessor, study = Path(config["predecessor"]), Path(config["study"])
    plan_sha = config["plan_sha256"]
    receipt = directory / "completed.json"
    intent = directory / "launch-intent.json"
    if receipt.is_file():
        require(read(receipt)["config"] == config, "Completed handoff belongs to another configuration")
        status(directory, "completed")
        return 0
    if intent.exists():
        # A supervisor could have died after Docker accepted the start.
        status(directory, "previous_launch_requires_reconciliation")
        return 1
    if prior_memoryarena_launch(study, config):
        status(directory, "independent_launch_present")
        return 1

    status(directory, "preverifying_launch")
    proof = prepare(config)
    # Only an audit marker. Every new process obtains a fresh in-memory proof.
    atomic(directory / "preverified.json", dict(pid=os.getpid(), indices=config["indices"],
           verified_utc=datetime.now(timezone.utc).isoformat()))
    status(directory, "waiting_for_appworld")
    stamps, verified = None, None
    checked_early = False
    while True:
        state = read(predecessor / "queue-status.json")["state"]
        if state == "failed":
            raise RuntimeError("The AppWorld queue reported failure before completing its collection")
        if not (predecessor / "results.json").is_file():
            pause(interval)
            continue
        if not checked_early:
            # The native collector publishes results.json last by atomic rename.
            # This read-only work overlaps service teardown. Never acquire a GPU
            # reservation, query GPUs or poll Docker while AppWorld is active.
            checked_early = True
            try:
                stamps, verified = check_collection(predecessor, directory, plan_sha, collect)
            except (OSError, KeyError, ValueError, TypeError):
                if state == "complete":
                    raise
                # A producer that is still settling its files gets one final
                # verification under both producer locks, never a partial pass.
            status(directory, "waiting_for_appworld_release")
            state = read(predecessor / "queue-status.json")["state"]
        if state != "complete":
            pause(interval)
            continue

        with ExitStack() as locks:
            try:
                for name in ("queue.lock", "execution.lock"):
                    locks.enter_context(lockfile(predecessor / name))
            except BlockingIOError:
                locks.close()
                pause(interval)
                continue
            if not producer_complete(predecessor):
                locks.close()
                pause(interval)
                continue
            if stamps != collection_stamp(predecessor):
                stamps, verified = check_collection(predecessor, directory, plan_sha, collect)
            require(digest(predecessor / "plan.json") == plan_sha, "Predecessor plan changed")
            try:
                containers = telemetry()
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                locks.close()
                status(directory, "waiting_for_docker_telemetry", reason=str(exc))
                pause(BUSY_POLL_SECONDS)
                continue
            # Check the name too, in case the producer replaced its container.
            if any(cid == config["prior_id"] or name == config["prior_name"] for cid, name in containers):
                locks.close()
                status(directory, "waiting_for_appworld_release")
                pause(BUSY_POLL_SECONDS)
                continue
            if prior_memoryarena_launch(study, config):
                status(directory, "independent_launch_present")
                return 1
            atomic(intent, {"config": config, "collection": verified})
            status(directory, "memoryarena_launching")

        code = launch(directory, config, proof)
        if code == 0:
            atomic(receipt, {"config": config, "collection": verified, "launcher_exit": 0})
            status(directory, "completed")
            return 0
        if code != BUSY_EXIT or prior_memoryarena_launch(study, config):
            status(directory, "launcher_stopped", exit_code=code)
            return 1
        # Only certified pre-start contention or incomplete telemetry may retry.
        os.replace(intent, directory / "last-prestart-contention.json")
        status(directory, "waiting_for_idle_gpus", indices=config["indices"],
               reason="pre-start contention or incomplete telemetry")
        pause(BUSY_POLL_SECONDS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predecessor", required=True, type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--prior-id", required=True, help="full ID of the originally observed AppWorld container")
    p.add_argument("--prior-name", required=True, help="originally observed AppWorld container name")
    p.add_argument("--actor-gpus", required=True, help="two physical GPU indices in actor TP rank order")
    p.add_argument("--embedding-gpus", required=True, help="one or two physical embedding GPU indices")
    p.add_argument("--gpu-uuids", required=True, help="physical UUIDs in actor then embedding order, separated by commas")
    p.add_argument("--replace-waiting-config", action="store_true",
                   help="archive and replace a stopped, undispatched handoff of this exact AppWorld run")
    p.add_argument("--detach", action="store_true", help="start the persistent CPU watcher and return")
    a = p.parse_args(argv)
    study = Path(os.environ["STUDY_ROOT"]).resolve(strict=True)
    root = a.predecessor.resolve(strict=True)
    locks = Path(os.environ["GPU_LOCK_DIR"]).resolve(strict=True)
    require(root.name == "full585" and len(root.parents) >= 5 and
            locks == (root.parents[4] / "gpu-workbench/locks").resolve(strict=True),
            "The AppWorld and MemoryArena launchers must use the same personal GPU locks")
    require(Path(os.environ["MODEL_DIR"]).resolve(strict=True).is_dir(), "Missing model directory")
    require(Path(__file__).resolve().parent == study / "deploy", "Use the staged handoff script")
    require(re.fullmatch("[0-9a-f]{64}", a.prior_id) and re.fullmatch("[0-9a-f]{64}", a.plan_sha256)
            and digest(root / "plan.json") == a.plan_sha256, "Predecessor identity or frozen plan mismatch")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", a.prior_name), "Invalid AppWorld container name")
    require(re.fullmatch(r"[0-9]+,[0-9]+", a.actor_gpus) and re.fullmatch(r"[0-9]+(?:,[0-9]+)?", a.embedding_gpus),
            "Expected two actor GPU indices and one or two embedding GPU indices")
    indices = [int(value) for value in (a.actor_gpus + "," + a.embedding_gpus).split(",")]
    require(len(indices) == len(set(indices)), "Every actor and embedding GPU index must be distinct")
    expected = a.gpu_uuids.split(",")
    require(len(expected) == len(set(expected)) == len(indices) and all(
        re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", uid) for uid in expected),
        "Expected a distinct physical GPU UUID for each index in actor then embedding order")
    config = dict(predecessor=str(root), study=str(study), plan_sha256=a.plan_sha256,
                  prior_id=a.prior_id, prior_name=a.prior_name,
                  indices=indices, gpu_uuids=expected, lock_directory=str(locks))
    os.umask(0o077)
    directory = study / "logs/appworld-full585-handoff"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    if a.detach:
        args = list(sys.argv[1:] if argv is None else argv)
        args.remove("--detach")
        with (directory / "watcher.log").open("ab") as log:
            child = subprocess.Popen([sys.executable, "-B", str(Path(__file__).resolve()), *args],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        for _ in range(80):
            code = child.poll()
            if code is not None:
                return code
            state = directory / "status.json"
            if state.exists() and read(state).get("pid") == child.pid:
                print(f"Armed CPU handoff watcher PID {child.pid}; status: {state}", flush=True)
                return 0
            time.sleep(0.1)
        raise RuntimeError("Watcher has not acknowledged startup; inspect watcher.log and status.json")
    try:
        guard = ExitStack()
        guard.enter_context(lockfile(directory / "watcher.lock", exclusive=True))
    except BlockingIOError:
        pinned = directory / "config.json"
        require(pinned.exists() and read(pinned) == config, "Another handoff watcher has a different configuration")
        print(f"Matching watcher already owns {directory}", flush=True)
        return 0
    with guard:
        pin_config(directory, config, a.replace_waiting_config)
        try:
            status(directory, "checking_predecessor")
            return wait(config, directory)
        except Exception as exc:
            status(directory, "blocked", reason=str(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
