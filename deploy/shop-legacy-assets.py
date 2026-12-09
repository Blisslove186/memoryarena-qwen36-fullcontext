"""Stage the interpreter and CPU-only wheels for the isolated WebShop service."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import subprocess

from wheels import fetch, stage

URL = "https://github.com/astral-sh/python-build-standalone/releases/download/20220502/cpython-3.8.13%2B20220502-x86_64-unknown-linux-gnu-install_only.tar.gz"
SHA256 = "884c6c4605c11685164237bad5f8f2773edcf3abb0637a83efa7912a54f658b3"
WHEELS = [
    ("https://download-r2.pytorch.org/whl/cpu/torch-1.11.0%2Bcpu-cp38-cp38-linux_x86_64.whl", "22997df8f3a3f9faed40ef9e7964d1869cafa0317cc4a5b115bfdf69323e8884"),
    ("https://github.com/explosion/spacy-models/releases/download/en_core_web_lg-3.4.1/en_core_web_lg-3.4.1-py3-none-any.whl", "7b1681d44181b1ae6517044c9beed90cb71faaa0d7dc92bf18fbe590847051d5"),
]


def interpreter():
    base = Path("/study/cache/wheels")
    binary = Path("/study/envs/shop-python-3813/bin/python3.8")
    if binary.exists():
        return
    piece_dir = base / "cpython-3.8.13-20220502.ranges"
    piece_dir.mkdir(exist_ok=True)
    total = fetch(URL, 0, 0, piece_dir / "size")
    stride = 4 * 1024**2

    def chunk(start):
        last = min(start + stride, total) - 1
        path = piece_dir / str(start)
        if not path.exists() or path.stat().st_size != last - start + 1:
            assert fetch(URL, start, last, path) == total
        return path

    with ThreadPoolExecutor(4) as pool:
        parts = list(pool.map(chunk, range(0, total, stride)))
    archive = base / "cpython-3.8.13+20220502-install_only.tar.gz"
    with archive.open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == SHA256
    target = binary.parent.parent
    target.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xzf", str(archive), "--strip-components=1", "-C", str(target)], check=True)
    subprocess.run([str(binary), "-c", "import sys; assert sys.version_info[:3] == (3,8,13)"], check=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(interpreter), *(pool.submit(stage, item) for item in WHEELS)]
        for result in futures:
            result.result()
