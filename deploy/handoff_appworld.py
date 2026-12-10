"""Wait for the native full585 collection and all four approved cards, then launch once."""

import argparse
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from handoff_collection import digest, read, require, verify_collection


CARDS = (0, 3, 4, 6)
BUSY_EXIT = 75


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


def released(root, prior_id, prior_name, running):
    """Both native producer locks are held shared by the caller during this check."""
    q, p = read(root / "queue-status.json"), read(root / "progress.json")
    if q["state"] != "complete" or p["state"] != "complete":
        return False
    require(q["result"] == str(root / "results.json") and p["active_batch"] is None and
            p["official_total"] == 585 and p["new_total"] == 405 and
            p["archived"] == {"normal": 54, "challenge": 126} and
            p["new_tasks"] == {"normal": 114, "challenge": 291},
            "Inconsistent AppWorld completion receipts")
    # The producer removes its own --rm container before writing queue complete.
    # A name match also catches a replacement attempt after the original one.
    return not any(cid == prior_id or name == prior_name for cid, name in running)


def docker_rows():
    from launch import docker
    rows = docker("ps", "-a", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}")
    return [line.split("\t", 1) for line in rows.splitlines()]


def gpu_cards():
    from launch import select
    return [g["uuid"] for g in select(CARDS)]


def launch_once(study, directory, expected):
    # launch.py reuses the predecessor's shared UUID locks, then samples GPU
    # telemetry again and compares the physical UUID order before docker create.
    env = dict(os.environ, MEMORYARENA_EXPECTED_GPU_UUIDS=",".join(expected))
    cmd = [sys.executable, "-B", str(study / "deploy/launch.py"), "0,3", "--embedding-gpus", "4,6"]
    with (directory / "memoryarena-launch.log").open("ab") as log:
        return subprocess.call(cmd, cwd=str(study), stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT, env=env)


def prior_memoryarena_launch(study):
    return (any((study / "logs").glob("*-hardware.json"))
            or any((study / "protocol").glob("service-mage-full-context-reference-*.json"))
            or any((study / "runs").glob("*/protocol.json")))


def wait(config, directory, *, interval=15, telemetry=docker_rows, cards=gpu_cards, launch=launch_once,
         collect=verify_collection, pause=time.sleep):
    predecessor, study = Path(config["predecessor"]), Path(config["study"])
    plan_sha, expected = config["plan_sha256"], config["gpu_uuids"]
    receipt = directory / "completed.json"
    intent = directory / "launch-intent.json"
    if receipt.is_file():
        require(read(receipt)["config"] == config, "Completed handoff belongs to another configuration")
        status(directory, "completed")
        return 0
    if intent.exists():
        # The prior supervisor might have died after Docker accepted the start.
        # The existing daemon/container can continue; never blindly repeat @1.
        status(directory, "previous_launch_requires_reconciliation")
        return 1
    verified = None
    stamps = None
    while True:
        stage = "waiting_for_appworld"
        if read(predecessor / "queue-status.json").get("state") == "failed":
            raise RuntimeError("The AppWorld queue reported failure before completing its collection")
        if (predecessor / "results.json").is_file():
            with ExitStack() as locks:
                try:
                    for name in ("queue.lock", "execution.lock"):
                        locks.enter_context(lockfile(predecessor / name))
                except BlockingIOError:
                    stage = "waiting_for_appworld_release"
                else:
                    try:
                        containers = telemetry()
                    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                        locks.close()
                        status(directory, "waiting_for_docker_telemetry", reason=str(exc))
                        pause(interval)
                        continue
                    if released(predecessor, config["prior_id"], config["prior_name"], containers):
                        require(digest(predecessor / "plan.json") == plan_sha, "Predecessor plan changed")
                        tracked = [predecessor / name for name in ("results.json", "normal-trajectories.json",
                                                                  "challenge-trajectories.json")]
                        current = [(s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
                                   for s in (p.stat() for p in tracked)]
                        if current != stamps:
                            status(directory, "verifying_appworld_raw_trajectories")
                            verified = collect(predecessor, plan_sha)
                            atomic(directory / "appworld-verified.json", verified)
                            stamps = current
                        try:
                            uuids = cards()
                        except (BlockingIOError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
                            status(directory, "waiting_for_all_four_idle", reason=str(exc))
                        else:
                            require(list(uuids) == expected, "Physical GPU mapping changed since this handoff was armed")
                            if prior_memoryarena_launch(study):
                                status(directory, "independent_launch_present")
                                return 1
                            atomic(intent, {"config": config, "collection": verified})
                            status(directory, "memoryarena_launching")
                            locks.close()  # Leave the predecessor's files unlocked throughout the successor.
                            code = launch(study, directory, expected)
                            if code == 0:
                                atomic(receipt, {"config": config, "collection": verified, "launcher_exit": 0})
                                status(directory, "completed")
                                return 0
                            if code != BUSY_EXIT or prior_memoryarena_launch(study):
                                status(directory, "launcher_stopped", exit_code=code)
                                return 1
                            # 75 is reserved for confirmed pre-start GPU/lock contention.
                            os.replace(intent, directory / "last-prestart-contention.json")
                            status(directory, "waiting_for_all_four_idle", reason="pre-start contention")
                        stage = None
                    else:
                        stage = "waiting_for_appworld_release"
        if stage:
            status(directory, stage)
        pause(interval)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predecessor", required=True, type=Path)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--prior-id", required=True, help="full ID of the originally observed AppWorld container")
    p.add_argument("--prior-name", required=True, help="originally observed AppWorld container name")
    p.add_argument("--gpu-uuids", required=True, help="ordered physical UUIDs of GPUs 0,3,4,6, separated by commas")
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
    expected = a.gpu_uuids.split(",")
    require(len(expected) == len(set(expected)) == 4 and all(
        re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", uid) for uid in expected),
        "Expected four distinct physical GPU UUIDs in 0,3,4,6 order")
    config = dict(predecessor=str(root), study=str(study), plan_sha256=a.plan_sha256,
                  prior_id=a.prior_id, prior_name=a.prior_name,
                  indices=list(CARDS), gpu_uuids=expected, lock_directory=str(locks))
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
        try:
            pinned = directory / "config.json"
            if pinned.exists():
                require(read(pinned) == config, "Previous handoff targeted a different configuration")
            else:
                atomic(pinned, config)
            status(directory, "checking_predecessor")
            return wait(config, directory)
        except Exception as exc:
            status(directory, "blocked", reason=str(exc))
            raise


if __name__ == "__main__":
    sys.exit(main())
