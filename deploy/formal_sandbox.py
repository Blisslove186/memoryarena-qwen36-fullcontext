"""Run each generated formal-reasoning code action in a disposable CPU container."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
import socketserver
import subprocess
import tempfile
import threading
import uuid


MAX_REQUEST = 2 * 1024**2
DOCKER = ("docker", "--host", "unix:///var/run/docker.sock")
TOOL = (
    "import json, sys; from math_actions import CodeExecutorAction; "
    "print(json.dumps({'output': CodeExecutorAction()(code=json.load(sys.stdin)['code'])}))"
)


def invoke(root, image, payload):
    name = "memoryarena-formal-tool-" + uuid.uuid4().hex
    env = {k: v for k, v in os.environ.items() if not k.startswith("DOCKER_")}
    mounts = {
        root / "envs/worker": "/study/envs/worker",
        root / "repos/MAGE/agentcore": "/tool/agentcore",
        root / "repos/MAGE/benchmark/math/math_actions.py": "/tool/math_actions.py",
    }
    command = [
        *DOCKER, "run", "--rm", "-i", "--name", name, "--runtime", "runc",
        "--network", "none", "--read-only", "--tmpfs", "/tmp:rw,nosuid,nodev,size=32m",
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "64", "--memory", "1g", "--cpus", "1",
        "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", "/tmp",
        "-e", "NVIDIA_VISIBLE_DEVICES=void", "-e", "PYTHONPATH=/tool",
        "-e", "LD_LIBRARY_PATH=/study/envs/worker/lib/python3.12/site-packages/torch/lib",
        "-e", "HOME=/tmp", "-e", "OPENBLAS_NUM_THREADS=1", "-e", "OMP_NUM_THREADS=1",
    ]
    for source, destination in mounts.items():
        command += ["--mount", f"type=bind,src={source},dst={destination},readonly"]
    command += [
        "--entrypoint", "/study/envs/worker/bin/python", image, "-B", "-c", TOOL,
    ]
    try:
        result = subprocess.run(
            command, input=json.dumps(payload), capture_output=True, text=True,
            env=env, timeout=155,
        )
        if result.returncode:
            raise RuntimeError(f"formal tool container failed: {result.stderr[-1800:]}")
        output = json.loads(result.stdout)["output"]
        if not isinstance(output, str):
            raise ValueError("formal tool returned a non-text observation")
        return output
    except subprocess.TimeoutExpired:
        subprocess.run(
            [*DOCKER, "rm", "-f", name], capture_output=True, timeout=12, env=env,
        )
        raise RuntimeError("formal tool container timed out") from None


class ToolHandler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(185)
        try:
            raw = self.rfile.readline(MAX_REQUEST + 1)
            if len(raw) > MAX_REQUEST or not raw.endswith(b"\n"):
                raise ValueError("invalid or oversized formal tool request")
            payload = json.loads(raw)
            if set(payload) != {"code"} or not isinstance(payload["code"], str):
                raise ValueError("formal tool expects a code string")
            output = invoke(self.server.root, self.server.image, payload)
            reply = {"output": output}
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.SubprocessError) as error:
            reply = {"error": str(error)}
        self.wfile.write(json.dumps(reply).encode("utf-8") + b"\n")


@contextmanager
def broker(root, image):
    with tempfile.TemporaryDirectory(prefix="formal-", dir=root / "tmp") as folder:
        path = Path(folder) / "code.sock"
        with socketserver.ThreadingUnixStreamServer(str(path), ToolHandler) as service:
            path.chmod(0o600)
            service.root, service.image = root, image
            task = threading.Thread(target=service.serve_forever, daemon=True)
            task.start()
            try:
                yield path
            finally:
                service.shutdown()
                task.join()
