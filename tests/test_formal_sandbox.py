import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch

from deploy.formal_sandbox import invoke


@patch.multiple(
    "deploy.formal_sandbox.os", getuid=Mock(return_value=1000),
    getgid=Mock(return_value=1000), create=True,
)
class FormalSandboxTests(unittest.TestCase):
    @patch("deploy.formal_sandbox.subprocess.run")
    def test_launch_only_mounts_code_and_dependencies(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, '{"output":"4"}', "")
        root = Path("/study-fixture")
        self.assertEqual(invoke(root, "image-fixture", {"code": "print(2+2)"}), "4")
        command = run.call_args.args[0]
        self.assertEqual(command[command.index("--network") + 1], "none")
        self.assertIn("--read-only", command)
        self.assertNotIn("--gpus", command)
        binds = [command[i + 1] for i, token in enumerate(command) if token == "--mount"]
        self.assertEqual(len(binds), 3)
        self.assertTrue(all(mount.endswith(",readonly") for mount in binds))
        self.assertNotIn(",dst=/study,", " ".join(binds))
        self.assertEqual(json.loads(run.call_args.kwargs["input"]), {"code": "print(2+2)"})

    @patch("deploy.formal_sandbox.subprocess.run")
    def test_timeout_removes_only_the_owned_container(self, run):
        run.side_effect = [subprocess.TimeoutExpired([], 155), None]
        with self.assertRaisesRegex(RuntimeError, "formal tool container timed out"):
            invoke(Path("/study-fixture"), "image-fixture", {"code": "print(2+2)"})
        launch, cleanup = [call.args[0] for call in run.call_args_list]
        self.assertEqual(cleanup[-3:], ["rm", "-f", launch[launch.index("--name") + 1]])
