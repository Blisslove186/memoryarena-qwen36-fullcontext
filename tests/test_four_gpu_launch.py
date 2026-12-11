"""CPU controls for the two disjoint tensor-parallel services."""
from contextlib import ExitStack, nullcontext, redirect_stderr
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
deploy = root / "deploy" if (root / "deploy").is_dir() else root.parent / "deploy"
sys.path.insert(0, str(deploy))
formal_sandbox = importlib.import_module("formal_sandbox")
launch = importlib.import_module("launch")


class FourGPU(unittest.TestCase):
    indices = [0, 3, 4, 6]
    cards = [{"uuid": f"GPU-00000000-0000-0000-0000-{i:012x}", "index": i} for i in indices]

    def test_cli_requires_explicit_distinct_cards(self):
        cli = launch.arguments(["0,3", "--embedding-gpus", "4,6"])
        self.assertEqual((cli.indices, cli.embedding_gpus, cli.tp), ([0, 3], [4, 6], 2))
        three = launch.arguments(["3,4", "--embedding-gpus", "6"])
        self.assertEqual((three.indices, three.embedding_gpus, three.tp, three.embedding_gpu), ([3, 4], [6], 2, None))
        self.assertEqual(launch.arguments(["0,3", "--embedding-gpu", "4"]).embedding_gpus, [4])
        self.assertEqual(launch.arguments(["0,3", "--embedding-url", "http://localhost:8021/v1/embeddings"]).embedding_gpus, [])
        for args in (["0,3"], ["0,3", "--embedding-gpus", "4,5,6"], ["0,3", "--embedding-gpus", "3,4"],
                     ["0,3", "--embedding-gpus", "4,4"], ["0,0", "--embedding-gpus", "4,6"],
                     ["0,3,4,6", "--reference-tp4", "--embedding-gpus", "1,2"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.arguments(args)

    def stage_files(self, base, qualified=True):
        for d in ["deploy", "envs/actor", "protocol", "logs", "locks", "model"]:
            (base / d).mkdir(parents=True)
        for filename in ["launch.py", "inventory.py", "check_weights.py", "model-files.json"]:
            shutil.copyfile(deploy / filename, base / "deploy" / filename)
        (base / "envs/actor/.verified").touch()
        (base / ".public-study-mage-full-context-v3").touch()
        (base / "protocol/manifest.json").write_text("{}")
        (base / "protocol/deployment.json").write_text('{"image_id":"image"}')
        ready = {"protocol": "mage-full-context-reference-v5", "files": {}}
        if qualified:
            receipt = "logs/embedding-config-tp1-probe.json"
            ready["local_embedding_tp1"] = {"runner": "pooling", "tensor_parallel_size": 1}
            blob = json.dumps(ready["local_embedding_tp1"]).encode()
            (base / receipt).write_bytes(blob)
            ready["files"][receipt] = hashlib.sha256(blob).hexdigest()
        (base / "protocol/cpu-ready.json").write_text(json.dumps(ready))
        (base / "protocol/model-verified.json").write_text(json.dumps({"revision": json.loads(launch.SPEC.read_bytes())["revision"], "files": {}}))

    def prepared(self, base, receipts, selections, *, cards=None, legacy_single_gpu=False, qualified=True):
        cards = self.cards if cards is None else cards
        indices = [c["index"] for c in cards]
        self.stage_files(base, qualified)
        uuids = [c["uuid"] for c in cards]
        previous = os.umask(0o077)
        with ExitStack() as cm:
            cm.callback(os.umask, previous)
            cm.enter_context(patch.dict(os.environ, MEMORYARENA_EXPECTED_GPU_UUIDS=",".join(uuids)))
            cm.enter_context(patch.object(launch.os, "getuid", return_value=1000, create=True))
            cm.enter_context(patch.object(launch.os, "getgid", return_value=1000, create=True))
            locks = cm.enter_context(patch.object(launch, "lock_now"))
            cm.enter_context(patch.object(launch.time, "sleep"))
            cm.enter_context(patch.object(launch, "docker", return_value="image"))
            cm.enter_context(patch.object(launch, "port", side_effect=[8006, 8007, 8008]))
            cm.enter_context(patch.object(launch, "check_weights"))
            cm.enter_context(patch.object(formal_sandbox, "broker", return_value=nullcontext(base / "broker.sock")))
            select = cm.enter_context(patch.object(launch, "select", side_effect=selections))
            def launch_stub(*args, before_start):
                before_start("a" * 64)
                receipts.append(args)
            cm.enter_context(patch.object(launch, "supervise", side_effect=launch_stub))
            launch.prepared_launch(base, base / "model", base / "locks", indices[:2], 2, False, indices[2:], None,
                                   legacy_single_gpu=legacy_single_gpu)
            self.assertEqual([Path(call.args[0].name).name for call in locks.call_args_list], sorted(uuids))
            self.assertTrue(all(call.args[0] == indices for call in select.call_args_list))
            self.assertEqual([c.kwargs for c in select.call_args_list], [{}, {}, {"ignore_container_id": "a" * 64}])

    def handoff_fixture(self, cm):
        base = Path(cm.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.stage_files(base)
        cm.callback(os.umask, os.umask(0o077))
        cm.enter_context(patch.object(launch, "_verified", None))
        cm.enter_context(patch.dict(os.environ, STUDY_ROOT=str(base), MODEL_DIR=str(base / "model"),
                                    GPU_LOCK_DIR=str(base / "locks")))
        cm.enter_context(patch.object(launch, "check_weights"))
        cm.enter_context(patch.object(launch.os, "getuid", return_value=1000, create=True))
        cm.enter_context(patch.object(launch.os, "getgid", return_value=1000, create=True))
        cm.enter_context(patch.object(formal_sandbox, "broker", return_value=nullcontext(base / "broker.sock")))
        config = dict(study=str(base), lock_directory=str(base / "locks"), indices=[3, 4, 6],
                      gpu_uuids=[c["uuid"] for c in self.cards[1:]], plan_sha256="a" * 64)
        return base, config

    def test_handoff_warm_path_hashes_before_locks_and_rechecks_all_three_times(self):
        with ExitStack() as cm:
            base, config = self.handoff_fixture(cm)
            hashes = cm.enter_context(patch.object(launch, "_verify_hashes", wraps=launch._verify_hashes))
            locks = cm.enter_context(patch.object(launch, "lock_now"))
            docker = cm.enter_context(patch.object(launch, "docker", return_value="image"))
            pause = cm.enter_context(patch.object(launch.time, "sleep"))
            selected = cm.enter_context(patch.object(launch, "select", return_value=self.cards[1:]))
            def staged(*args, before_start):
                before_start("a" * 64)
            cm.enter_context(patch.object(launch, "supervise", side_effect=staged))
            ticket = launch.preverify_for_handoff(config)
            hashes.assert_called_once()
            locks.assert_not_called()
            selected.assert_not_called()
            docker.assert_not_called()
            self.assertFalse((base / ".study.lock").exists())
            self.assertEqual(launch.launch_handoff(config, ticket), 0)
            hashes.assert_called_once()
            self.assertEqual([Path(c.args[0].name).name for c in locks.call_args_list],
                             [".study.lock", *sorted(config["gpu_uuids"])])
            self.assertEqual(selected.call_count, 3)
            pause.assert_called_once_with(0.2)
            hardware = json.loads(next((base / "logs").glob("*-hardware.json")).read_bytes())
            self.assertTrue(hardware["reused_preverification"])

    def test_invalid_token_changed_target_and_stale_inputs_cannot_skip_hashes(self):
        with ExitStack() as cm:
            base, config = self.handoff_fixture(cm)
            cm.enter_context(patch.object(launch, "lock_now"))
            cm.enter_context(patch.object(launch, "docker", return_value="image"))
            cm.enter_context(patch.object(launch, "select", side_effect=launch.ResourcesBusy("in use")))
            cm.enter_context(redirect_stderr(io.StringIO()))
            ticket = launch.preverify_for_handoff(config)
            hashes = cm.enter_context(patch.object(launch, "_verify_hashes", wraps=launch._verify_hashes))
            self.assertEqual(launch.launch_handoff(config, ticket), 75)
            hashes.assert_not_called()
            for index, (target, token) in enumerate(((config, object()), (config, None),
                                                     (dict(config, plan_sha256="b" * 64), ticket)), 1):
                self.assertEqual(launch.launch_handoff(target, token), 75)
                self.assertEqual(hashes.call_count, index)
            path = base / "logs/embedding-config-tp1-probe.json"
            stamp = path.stat()
            replacement = path.with_suffix(".replacement")
            replacement.write_bytes(b"!" * stamp.st_size)
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            replacement.replace(path)
            with self.assertRaisesRegex(RuntimeError, "preparation inputs changed"):
                launch.launch_handoff(config, ticket)
            self.assertEqual(hashes.call_count, 4)
            ready = base / "protocol/cpu-ready.json"
            ready.write_bytes(ready.read_bytes() + b" ")
            with self.assertRaisesRegex(RuntimeError, "CPU readiness changed"):
                launch.launch_handoff(config, ticket)

    def test_preverification_rejects_mutation_between_lock_and_container_start(self):
        with ExitStack() as cm:
            base, config = self.handoff_fixture(cm)
            cm.enter_context(patch.object(launch, "lock_now"))
            cm.enter_context(patch.object(launch.time, "sleep"))
            cm.enter_context(patch.object(launch, "docker", return_value="image"))
            cm.enter_context(patch.object(launch, "select", return_value=self.cards[1:]))
            def staged(*args, before_start):
                (base / "protocol/manifest.json").write_bytes(b"changed after lock")
                before_start("a" * 64)
            cm.enter_context(patch.object(launch, "supervise", side_effect=staged))
            ticket = launch.preverify_for_handoff(config)
            with self.assertRaisesRegex(RuntimeError, "before Docker start"):
                launch.launch_handoff(config, ticket)
            self.assertFalse(list((base / "logs").glob("*-hardware.json")))

    def test_handoff_docker_inventory_churn_waits_but_uuid_changes_abort(self):
        with ExitStack() as cm:
            base, config = self.handoff_fixture(cm)
            cm.enter_context(patch.object(launch, "lock_now"))
            cm.enter_context(patch.object(launch, "docker", return_value="image"))
            cm.enter_context(redirect_stderr(io.StringIO()))
            ticket = launch.preverify_for_handoff(config)
            unavailable = dict(warnings=["Docker container list changed"], allocation={"status": "absent"}, gpus=[])
            with patch.object(launch, "inventory_snapshot", return_value=unavailable):
                self.assertEqual(launch.launch_handoff(config, ticket), 75)
            with patch.object(launch, "select", return_value=self.cards[:3]), self.assertRaisesRegex(RuntimeError, "UUIDs"):
                launch.launch_handoff(config, ticket)
            self.assertFalse(list((base / "logs").glob("*-hardware.json")))

    def test_same_size_mtime_model_replacement_requires_strong_weight_verification(self):
        with ExitStack() as cm:
            base, config = self.handoff_fixture(cm)
            weight = base / "model/fake.safetensors"
            weight.write_bytes(b"abc")
            stamp = weight.stat()
            record = base / "protocol/model-verified.json"
            data = json.loads(record.read_bytes())
            data["files"][weight.name] = [stamp.st_size, stamp.st_mtime_ns]
            record.write_text(json.dumps(data))
            ticket = launch.preverify_for_handoff(config)
            replacement = weight.with_suffix(".new")
            replacement.write_bytes(b"xyz")
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            replacement.replace(weight)
            cm.enter_context(patch.object(launch, "lock_now"))
            launch.check_weights.side_effect = [None, ValueError("changed model")]
            with self.assertRaisesRegex(ValueError, "changed model"):
                launch.launch_handoff(config, ticket)
            self.assertEqual(len(launch.check_weights.call_args.args), 2)

    def test_physical_mapping_lock_recheck_and_docker_devices(self):
        receipts = []
        uuids = [c["uuid"] for c in self.cards]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            self.prepared(base, receipts, [self.cards] * 3)
            cmd, _, monitored = receipts[0]
            self.assertEqual(monitored, uuids)
            self.assertEqual(cmd[cmd.index("--gpus") + 1], '"device=' + ",".join(uuids) + '"')
            env = dict(cmd[i + 1].split("=", 1) for i, key in enumerate(cmd) if key == "-e")
            self.assertEqual(env["ACTOR_GPU_UUIDS"], ",".join(uuids[:2]))
            self.assertEqual(env["EMBED_GPU_UUIDS"], ",".join(uuids[2:]))
            self.assertEqual(env["NVIDIA_VISIBLE_DEVICES"], ",".join(uuids))
            self.assertEqual((env["TP"], env["EMBED_TP"]), ("2", "2"))
            self.assertEqual(env["VLLM_EMBEDDING_URL"], "http://127.0.0.1:8008/v1/embeddings")
            self.assertTrue(env["EXPERIMENT_OUTPUT"].endswith("-embedtp2"))
            hardware = json.loads(next((base / "logs").glob("*-hardware.json")).read_bytes())
            self.assertEqual((hardware["actor_cards"], hardware["embedding_cards"]), (self.cards[:2], self.cards[2:]))

        for snapshots in ([list(reversed(self.cards))], [self.cards, list(reversed(self.cards))],
                          [self.cards, self.cards, list(reversed(self.cards))]):
            with self.subTest(recheck=len(snapshots)), tempfile.TemporaryDirectory() as directory:
                receipts = []
                with self.assertRaisesRegex(RuntimeError, "UUIDs"):
                    self.prepared(Path(directory), receipts, snapshots)
                self.assertFalse(receipts)
                self.assertFalse(list((Path(directory) / "logs").glob("*-hardware.json")))
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            receipts = []
            with self.assertRaises(launch.ResourcesBusy):
                self.prepared(base, receipts, [self.cards, self.cards, launch.ResourcesBusy("card 3 unavailable")])
            self.assertFalse(receipts)
            self.assertFalse(list((base / "logs").glob("*-hardware.json")))

    def test_three_card_profile_never_allocates_gpu_zero_and_preserves_legacy_paths(self):
        cards = self.cards[1:]  # physical 3,4 actor; physical 6 embedding
        uuids = [c["uuid"] for c in cards]
        for legacy, suffix in ((False, "-embedtp1"), (True, "")):
            with self.subTest(legacy=legacy), tempfile.TemporaryDirectory() as directory:
                base = Path(directory)
                receipts = []
                self.prepared(base, receipts, [cards] * 3, cards=cards, legacy_single_gpu=legacy, qualified=not legacy)
                cmd, _, monitored = receipts[0]
                self.assertEqual(monitored, uuids)
                self.assertNotIn(self.cards[0]["uuid"], " ".join(cmd))
                self.assertEqual(cmd[cmd.index("--gpus") + 1], '"device=' + ",".join(uuids) + '"')
                env = dict(cmd[i + 1].split("=", 1) for i, key in enumerate(cmd) if key == "-e")
                self.assertEqual(env["ACTOR_GPU_UUIDS"], ",".join(uuids[:2]))
                self.assertEqual(env["EMBED_GPU_UUIDS"], uuids[2])
                self.assertEqual(env["NVIDIA_VISIBLE_DEVICES"], ",".join(uuids))
                self.assertEqual((env["TP"], env["EMBED_TP"]), ("2", "1"))
                self.assertEqual(env["MAGE_EMBEDDING_SOURCE"], "managed")
                self.assertEqual(env["VLLM_EMBEDDING_URL"], "http://127.0.0.1:8008/v1/embeddings")
                profile = "mage-full-context-reference-v5" + suffix
                self.assertEqual(env["EXPERIMENT_OUTPUT"], "/study/runs/" + profile)
                self.assertEqual(env["MEMORYARENA_SERVICE_RECEIPT"], "/study/protocol/service-" + profile + ".json")
                self.assertEqual(env["MAGE_SEARCH_LIVE_RECEIPT"], "/study/protocol/mage-search-live" + suffix + ".json")
                self.assertEqual(env.get("MAGE_MANAGED_EMBED_PROFILE"), None if legacy else profile)
                hardware = json.loads(next((base / "logs").glob("*-hardware.json")).read_bytes())
                self.assertEqual((hardware["embedding_tp"], hardware["protocol_profile"], hardware["output"]),
                                 (1, profile, "/study/runs/" + profile))

        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            receipts = []
            with self.assertRaises(launch.ResourcesBusy):
                self.prepared(base, receipts, [cards, cards, launch.ResourcesBusy("card 6 unavailable")], cards=cards)
            self.assertFalse(receipts)
            self.assertFalse(list((base / "logs").glob("*-hardware.json")))
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "single-GPU embedding CPU verification"):
                self.prepared(Path(directory), [], [], cards=cards, qualified=False)

    def test_retry_only_when_resource_is_confirmed_busy(self):
        def snapshot(**gpu):
            return dict(warnings=[], allocation={"status": "absent"}, gpus=[dict(index=0, reason="", **gpu)])
        busy = snapshot(state="busy", idle=False, compute_processes=1, memory_used=2600)
        unknown = snapshot(state="unknown", idle=False, compute_processes=None, memory_used=None)
        with patch.object(launch, "inventory_snapshot", return_value=busy), self.assertRaises(launch.ResourcesBusy):
            launch.select([0])
        with patch.object(launch, "inventory_snapshot", return_value=unknown), self.assertRaisesRegex(RuntimeError, "Cannot verify") as error:
            launch.select([0])
        self.assertNotIsInstance(error.exception, launch.ResourcesBusy)

    def test_competition_during_docker_create_never_starts_the_staged_container(self):
        cid = "a" * 64
        with patch.object(launch, "docker", return_value=cid) as docker, patch.object(launch, "cleanup_owned") as clean:
            def occupied(created):
                self.assertEqual(created, cid)
                raise launch.ResourcesBusy("card 4 unavailable")
            with self.assertRaises(launch.ResourcesBusy):
                launch.supervise(["create"], "launch=test", [], before_start=occupied)
            docker.assert_called_once_with("create", timeout=120)
            clean.assert_called_once_with("launch=test", cid, False)

    def test_process_masks_with_shell_peer_services(self):
        for embed_mask, embed_tp in (("GPU-C,GPU-D", "2"), ("GPU-C", "1")):
            with self.subTest(embed_tp=embed_tp):
                self.run_peer_services(embed_mask, embed_tp)

    def run_peer_services(self, embed_mask, embed_tp):
        bash = shutil.which("bash")
        if os.name == "nt" and shutil.which("git"):
            bash = str(Path(shutil.which("git")).resolve().parents[1] / "bin/bash.exe")
        if not bash or not Path(bash).is_file():
            self.skipTest("requires bash")
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            for d in ("deploy", "envs/actor/bin", "logs", "tools"):
                (base / d).mkdir(parents=True)
            script = (deploy / "run-inside.sh").read_text().replace("/study/", "./").replace("cd /workspace/MAGE", "cd .")
            (base / "run.sh").write_text(script)
            (base / "deploy/runtime.sh").write_text(
                'MEMORYARENA_SEARCH_PYTHON=./tools/search\n'
                'MEMORYARENA_SHOP_SERVICE_PYTHON=./tools/shop\nbp=./tools/worker\n'
                'export PATH="$PWD/tools:$PATH"\n')
            def stub(path, commands):
                p = base / path
                p.write_text('#!/usr/bin/env bash\n' + commands)
                p.chmod(0o755)
            # Neither service may wait for the other to become ready before
            # beginning its device checks. A serial launcher times out here.
            stub("envs/actor/bin/python", 'printf "%s|%s\\n" "$CUDA_VISIBLE_DEVICES" "$*" >> gpu.log\n'
                 'if [[ "$1" == "-m" ]]; then exec sleep 30; fi\n'
                 'if [[ "$1" == "-c" ]]; then touch embed-check; else touch actor-check; fi\n'
                 'for i in {1..80}; do [[ -f actor-check && -f embed-check ]] && exit 0; sleep 0.05; done\n'
                 'exit 1\n')
            stub("tools/search", '[[ -f actor-check && -f embed-check ]] || exit 1\n'
                 'echo "search|$CUDA_VISIBLE_DEVICES" >> cpu.log\n')
            stub("tools/shop", 'echo "shop|$CUDA_VISIBLE_DEVICES" >> cpu.log\nexec sleep 30\n')
            stub("tools/worker", 'echo "worker|$CUDA_VISIBLE_DEVICES" >> cpu.log\n')
            stub("tools/curl", 'for i in {1..80}; do [[ -f actor-check && -f embed-check ]] && exit 0; sleep 0.05; done\n'
                 'exit 1\n')
            env = dict(os.environ, LAUNCH_ID="stub", ACTOR_GPU_UUIDS="GPU-A,GPU-B", EMBED_GPU_UUIDS=embed_mask,
                       MAGE_EMBEDDING_SOURCE="managed", EMBED_TP=embed_tp, TP="2", EMBED_PORT="8082",
                       MODEL_PORT="8083", SHOP_PORT="8084", EXPERIMENT_OUTPUT="./result",
                       VLLM_EMBEDDING_URL="http://127.0.0.1:8082/v1/embeddings", MAGE_SEARCH_LIVE_RECEIPT="test")
            p = subprocess.run([bash, "run.sh"], cwd=base, env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(p.returncode, 0, p.stderr)
            commands = (base / "gpu.log").read_text().splitlines()
            self.assertEqual(sum(row.startswith("GPU-A,GPU-B|") for row in commands), 2)
            self.assertEqual(sum(row.startswith(embed_mask + "|") for row in commands), 2)
            for name, tp in (("Qwen/Qwen3-Embedding-8B", embed_tp), ("Qwen/Qwen3.6-27B", "2")):
                [cmd] = [row for row in commands if "--served-model-name " + name in row]
                self.assertIn("--tensor-parallel-size " + tp, cmd)
                self.assertIn("--host 127.0.0.1", cmd)
            self.assertEqual(sorted((base / "cpu.log").read_text().splitlines()), ["search|", "shop|", "worker|", "worker|"])


if __name__ == "__main__":
    unittest.main()
