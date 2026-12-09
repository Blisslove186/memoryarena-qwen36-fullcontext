"""Sample worker RSS and vLLM queue/cache metrics independently of actor inputs."""

import json
import os
from pathlib import Path
import resource
import threading
import time
from urllib.request import ProxyHandler, build_opener


class Monitor:
    def __init__(self, path):
        self.path = path
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=7)

    def sample(self):
        url = (
            os.getenv("ACTOR_BASE_URL", "http://127.0.0.1:8004/v1")
            .rstrip("/")
            .removesuffix("/v1")
            + "/metrics"
        )
        opener = build_opener(ProxyHandler({}))
        keys = (
            "vllm:num_requests_running",
            "vllm:num_requests_waiting",
            "vllm:kv_cache_usage_perc",
            "vllm:gpu_cache_usage_perc",
        )
        with self.path.open("a", encoding="utf8") as f:
            while not self.stop.is_set():
                row = {
                    "unix_time": time.time(),
                    "worker_peak_rss_kib": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                }
                for name in ("memory.current", "memory.peak"):
                    cgroup = Path("/sys/fs/cgroup") / name
                    if cgroup.is_file():
                        row[name + "_bytes"] = int(cgroup.read_text())
                try:
                    with opener.open(url, timeout=5) as response:
                        row["vllm"] = [
                            line
                            for line in response.read().decode().splitlines()
                            if line.startswith(keys)
                        ]
                except OSError as err:
                    row["metrics_error"] = str(err)
                f.write(json.dumps(row) + "\n")
                f.flush()
                self.stop.wait(15)
