import hashlib
import importlib
import json
import os
from contextlib import nullcontext
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

root = Path(__file__).resolve().parents[1]
deploy = root / "deploy" if (root / "deploy").is_dir() else root.parent / "deploy"
sys.path.insert(0, str(deploy))
handoff = importlib.import_module("handoff_appworld")
checks = importlib.import_module("handoff_collection")


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")
    return fingerprint(path)


def fingerprint(path):
    return dict(path=str(path), bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def trajectories(ids):
    # Deliberately use compact JSON and reversed field order.
    step = dict(step=1, raw_text="演示", code="1", output="1", usage={}, metadata={})
    common = [dict(task_id=t, steps=1, infra_error=False, completed=True) for t in ids]
    return dict(statuses=[dict(r, instruction="example", finished_at="time", trajectory=[step]) for r in common],
                cells=[dict(r, reward=1, scored=True) for r in common])


class HandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.a, self.study, self.logs = base / "full585", base / "study", base / "watcher"
        self.a.mkdir()
        self.logs.mkdir()
        self.study.mkdir()
        self.cfg = dict(predecessor=str(self.a), study=str(self.study), plan_sha256=put(self.a / "plan.json", {})["sha256"],
                        prior_id="0" * 64, prior_name="fixture", gpu_uuids=list("abcd"), indices=[0, 3, 4, 6],
                        lock_directory=str(base / "locks"))
        self.collect = Mock(return_value={"total": 585})
        self.prepare = Mock(return_value=object())
        self.launch = Mock(return_value=0)
        self.ready = dict(state="complete", result=str(self.a / "results.json"))
        put(self.a / "queue-status.json", self.ready)
        put(self.a / "progress.json", dict(state="complete", active_batch=None, official_total=585, new_total=405,
                                          archived={"normal": 54, "challenge": 126},
                                          new_tasks={"normal": 114, "challenge": 291}))
        for name in ("results.json", "normal-trajectories.json", "challenge-trajectories.json"):
            put(self.a / name, {})
        for name in ("queue.lock", "execution.lock"):
            (self.a / name).touch()

    def wait(self, **kwargs):
        defaults = dict(telemetry=lambda: [], prepare=self.prepare,
                        launch=self.launch, collect=self.collect, pause=Mock(side_effect=AssertionError("extra poll")))
        if os.name != "posix":
            locks = patch.object(handoff, "lockfile", lambda *args, **kw: nullcontext())
        else:
            locks = nullcontext()
        with locks:
            return handoff.wait(self.cfg, self.logs, **dict(defaults, **kwargs))

    def test_waits_for_release_and_every_idle_card_and_launches_only_once(self):
        # A replacement with the same predecessor name must also be gone.
        running = Mock(side_effect=[[(self.cfg["prior_id"], "renamed")], [("other", "fixture")], [], []])
        self.launch.side_effect = [75, 0]
        delays = Mock()
        self.assertEqual(self.wait(telemetry=running, pause=delays), 0)
        self.assertEqual(self.launch.call_count, 2)  # first admission lost, no inference
        self.assertTrue(all(args[0][0] == handoff.BUSY_POLL_SECONDS for args in delays.call_args_list))
        for args in self.launch.call_args_list:
            self.assertIs(args[0][-1], self.prepare.return_value)
        self.assertEqual(self.collect.call_count, 1)
        self.assertEqual(self.wait(), 0)
        self.prepare.assert_called_once_with(self.cfg)
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(checks.read(self.logs / "status.json")["state"], "completed")

    def test_partial_progress_stale_uuid_and_unknown_launch_outcome_never_dispatch(self):
        put(self.a / "queue-status.json", dict(state="running"))
        telemetry = Mock()
        with self.assertRaisesRegex(AssertionError, "extra poll"):
            self.wait(telemetry=telemetry)
        self.collect.assert_called_once()
        telemetry.assert_not_called()
        self.launch.assert_not_called()
        put(self.a / "queue-status.json", self.ready)
        self.launch.side_effect = ValueError("GPU mapping changed before start")
        with self.assertRaisesRegex(ValueError, "GPU mapping"):
            self.wait()
        self.assertTrue((self.logs / "launch-intent.json").is_file())
        self.assertEqual(self.wait(), 1)
        self.launch.assert_called_once()

    def test_early_publication_verification_and_fast_file_only_polling(self):
        put(self.a / "queue-status.json", dict(state="running"))
        result = self.a / "results.json"
        result.unlink()
        telemetry = Mock(return_value=[])
        ticks = []

        def tick(delay):
            self.assertEqual(delay, 0.2)
            self.assertFalse((self.logs / "launch-intent.json").exists())
            self.prepare.assert_called_once_with(self.cfg)
            self.launch.assert_not_called()
            telemetry.assert_not_called()
            ticks.append(delay)
            if len(ticks) == 1:
                self.collect.assert_not_called()
                put(result, {"final": True})
            else:
                self.assertEqual(len(ticks), 2)
                self.collect.assert_called_once()
                put(self.a / "queue-status.json", self.ready)

        self.assertEqual(self.wait(pause=tick, telemetry=telemetry), 0)
        self.assertEqual(len(ticks), 2)
        self.collect.assert_called_once()
        telemetry.assert_called_once()
        self.assertEqual(checks.read(self.logs / "preverified.json")["pid"], os.getpid())

    def test_aggregate_changed_or_unreadable_during_teardown_forces_reverification(self):
        put(self.a / "queue-status.json", dict(state="running"))
        self.collect.side_effect = [{"total": 585}, ValueError("trajectory digest changed")]

        def replace_aggregate(_):
            put(self.a / "challenge-trajectories.json", {"new": True})
            put(self.a / "queue-status.json", self.ready)

        with self.assertRaisesRegex(ValueError, "digest changed"):
            self.wait(pause=replace_aggregate)
        self.assertEqual(self.collect.call_count, 2)
        self.launch.assert_not_called()
        self.assertFalse((self.logs / "launch-intent.json").exists())

    def test_stale_preverified_marker_never_authorizes_a_new_process(self):
        put(self.logs / "preverified.json", {"pid": 1234, "indices": self.cfg["indices"]})
        self.prepare.side_effect = RuntimeError("CPU readiness mismatch")
        with self.assertRaisesRegex(RuntimeError, "readiness mismatch"):
            self.wait()
        self.launch.assert_not_called()
        self.assertFalse((self.logs / "launch-intent.json").exists())

    def test_post_start_errors_and_independent_launch_are_never_retried(self):
        self.launch.return_value = 1
        self.assertEqual(self.wait(), 1)
        self.assertEqual(self.wait(), 1)
        self.assertEqual(self.launch.call_count, 1)
        (self.logs / "launch-intent.json").unlink()
        put(self.study / "logs/another-hardware.json", {"embedding_tp": 2, "tp": 2})
        self.assertEqual(self.wait(), 1)
        self.assertEqual(self.launch.call_count, 1)

    def test_three_card_handoff_uses_same_frozen_devices_for_verification_and_launch(self):
        previous = self.cfg
        self.cfg = {**previous, "prior_id": "1" * 64, "indices": [3, 4, 6], "gpu_uuids": list("bcd")}
        # Historical receipts for the old four-card/unsuffixed TP1 outputs
        # must not masquerade as a new attempt against the embedtp1 output.
        put(self.study / "logs/2020-hardware.json", {"embedding_tp": 2, "tp": 2})
        put(self.study / "protocol/service-mage-full-context-reference-v5.json", {})
        launcher = importlib.import_module("launch")
        with patch.object(launcher, "preverify_for_handoff") as probe, \
                patch.object(launcher, "launch_handoff", return_value=0) as invoke:
            self.assertEqual(self.wait(prepare=handoff.preverify, launch=handoff.launch_once), 0)
        probe.assert_called_once_with(self.cfg)
        invoke.assert_called_once_with(self.cfg, probe.return_value)
        self.assertEqual(invoke.call_args[0][0]["indices"], [3, 4, 6])
        self.assertEqual(invoke.call_args[0][0]["gpu_uuids"], list("bcd"))
        self.assertEqual(checks.read(self.logs / "completed.json")["config"], self.cfg)

    def test_migrate_only_an_undispatched_waiter_of_the_same_study(self):
        old = self.cfg
        new = {**old, "prior_id": "1" * 64, "indices": [3, 4, 6], "gpu_uuids": list("bcd")}
        put(self.logs / "config.json", old)
        put(self.logs / "status.json", {"state": "waiting_for_appworld"})
        with self.assertRaisesRegex(ValueError, "different frozen configuration"):
            handoff.pin_config(self.logs, new, False)
        with self.assertRaisesRegex(ValueError, "different predecessor"):
            handoff.pin_config(self.logs, {**new, "plan_sha256": "0" * 64}, True)
        put(self.logs / "launch-intent.json", {})
        with self.assertRaisesRegex(ValueError, "Previous launch"):
            handoff.pin_config(self.logs, new, True)
        (self.logs / "launch-intent.json").unlink()
        path = self.study / "logs/2025-hardware.json"
        put(path, {"protocol_profile": "mage-full-context-reference-v5-embedtp2"})
        with self.assertRaisesRegex(ValueError, "Existing launch evidence"):
            handoff.pin_config(self.logs, new, True)
        put(path, {"tp": 4, "embedding_tp": 1})
        handoff.pin_config(self.logs, new, True)
        handoff.pin_config(self.logs, new, True)
        self.assertEqual(checks.read(self.logs / "config.json"), new)
        saved = list(self.logs.glob("migration-*.json"))
        self.assertEqual(len(saved), 1)
        self.assertEqual(checks.read(saved[0])["previous_config"], old)
        self.assertEqual(checks.read(saved[0])["previous_status"]["state"], "waiting_for_appworld")

    def test_three_card_profile_with_independent_start_cannot_repeat(self):
        self.cfg.update(indices=[3, 4, 6], gpu_uuids=list("bcd"))
        target = "mage-full-context-reference-v5-embedtp1"
        for path, content in (
            ("logs/2025-hardware.json", {"protocol_profile": target}),
            (f"protocol/service-{target}.json", {}),
            (f"runs/{target}/protocol.json", {}),
        ):
            with self.subTest(path=path):
                put(self.study / path, content)
                self.assertEqual(self.wait(), 1)
                self.launch.assert_not_called()
                (self.study / path).unlink()

    @unittest.skipUnless(os.name == "posix", "requires Linux flock")
    def test_real_predecessor_flocks_and_release_before_successor(self):
        import fcntl
        telemetry = Mock()
        for name in ("queue.lock", "execution.lock"):
            with (self.a / name).open("rb") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                with self.assertRaisesRegex(AssertionError, "extra poll"):
                    self.wait(telemetry=telemetry)
        self.assertEqual(self.collect.call_count, 2)
        telemetry.assert_not_called()
        self.launch.assert_not_called()

        def launch(*args):
            with handoff.lockfile(self.a / "queue.lock", exclusive=True), handoff.lockfile(self.a / "execution.lock", exclusive=True):
                return 0

        self.assertEqual(self.wait(launch=launch), 0)

    def test_split_checks_every_raw_output_and_the_official_digest(self):
        ids = ["a_1", "a_2", "a_3"]
        path = self.a / "normal-trajectories.json"
        rows = trajectories(ids)
        record = put(path, rows)
        self.assertEqual(checks.verify_split(path, record, ids, 3)["sgc"]["success"], 1)
        with self.assertRaisesRegex(ValueError, "checksum"):
            checks.verify_split(path, {**record, "sha256": "1" * 64}, ids, 3)
        del rows["statuses"][1]["trajectory"][0]["raw_text"]
        with self.assertRaises((ValueError, KeyError)):
            checks.verify_split(path, put(path, rows), ids, 3)

    def test_native_batch_requires_the_real_environment_files(self):
        name, attempt, tid = "remaining-normal-01", "attempt-aabbccddeeff", "a_1"
        job = dict(name=name, stage="normal", split="test_demo", task_ids=[tid])
        base = self.a / name / attempt
        put(self.a / name / "accepted.json", dict(attempt=attempt, task_ids=[tid]))
        config = dict(task_ids=[tid], model="actor", dataset="test_demo", appworld_root=str(self.a / "world"),
                      experiment_name="example")
        items = {"complete.json": {"stage": "normal", "scored_tasks": 1}, "evaluation.json": {},
                 "trial1/trial.json": {}, "trial1/runner_output.json": {}, "trial1/runner_config.json": config}
        files = {k: put(base / k, v) for k, v in items.items()}
        experiment = self.a / "world/experiments/outputs/example"
        taskdir = experiment / "tasks" / tid
        native_files = []
        for name in checks.NATIVE_FILES | {"dbs/example.db"}:
            rec = put(taskdir / name, {})
            native_files.append({**rec, "path": name})
        native = dict(path=str(experiment), tasks={tid: dict(path=str(taskdir), files=native_files)})
        source = dict(split=job["split"], scored_tasks=1, files=files, appworld_native=native, stage_path=str(base))
        checks.verify_batch(self.a, job, source, "actor")
        (taskdir / "logs/api_calls.jsonl").unlink()
        with self.assertRaisesRegex(ValueError, "Missing or changed"):
            checks.verify_batch(self.a, job, source, "actor")

    def test_full585_checks_frozen_rosters_archived_batches_and_paper_metrics(self):
        self.maxDiff = None
        archive = self.a.parent / "full180"
        prior, fresh, groups, all_ids = [], [], {}, {}
        for stage, (total, keep, count) in checks.SPLITS.items():
            ids = [f"{stage}{i}_{v}" for i in range(total // 3) for v in (1, 2, 3)]
            all_ids[stage] = ids
            def job(name, selected):
                return {"name": name, "stage": stage, "split": "test_" + stage, "task_ids": selected}
            prior.extend([job("initial-" + stage, ids[:3]), job("delta-" + stage, ids[3:keep])])
            for i in range(count):
                fresh.append(job(f"remaining-{stage}-{i + 1:02d}", ids[keep + i::count]))
            path = self.a / (stage + "-trajectories.json")
            record = put(path, trajectories(ids))
            groups[stage] = dict(split="test_" + stage, trajectories=str(path), trajectories_file=record,
                                 batches={j["name"]: {} for j in prior + fresh if j["stage"] == stage},
                                 **checks.verify_split(path, record, ids, 3))
        archive_inputs = {k: put(archive / (k + ".json"), v) for k, v in (("plan", {"batches": prior}), ("results", {}))}
        plan = dict(archive=archive_inputs, cohort="full585", model="Qwen/Qwen3.6-27B", model_revision=checks.REVISION,
                    scorer="AppWorld native", paper_harness="Initial", trials=1, official_task_ids=all_ids, batches=fresh,
                    expected_settings={"max_steps": 3})
        plan_ref = put(self.a / "plan.json", plan)
        result = dict(status="complete", cohort="full585", model=plan["model"], model_revision=checks.REVISION,
                      scoring=plan["scorer"], plan=plan_ref, trials=1, reused_tasks=180, new_tasks=405,
                      scored_tasks=585, stages=groups)
        put(self.a / "results.json", result)
        with patch.object(checks, "verify_batch") as batches:
            self.assertEqual(checks.verify_collection(self.a, plan_ref["sha256"])["total"], 585)
            self.assertEqual(batches.call_count, 17)
            groups["normal"]["sgc"]["success"] = 0
            put(self.a / "results.json", result)
            with self.assertRaisesRegex(ValueError, "Paper metrics"):
                checks.verify_collection(self.a, plan_ref["sha256"])
