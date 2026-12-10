"""Host-side CPU control, using the same Unix socket and disposable container as evaluation."""
import json
from pathlib import Path
import socket
import sys

from formal_sandbox import broker


def main(root, image):
    code = (
        "from pathlib import Path\n"
        "assert not any(Path(p).exists() for p in "
        "('/study/assets','/study/protocol','/study/runs','/model','/var/run/docker.sock','/dev/nvidia0'))\n"
        "assert set(p.name for p in Path('/sys/class/net').iterdir()) == {'lo'}\n"
        "import sympy, numpy\n"
        "print('FORMAL-CONTROL', sympy.factorial(4), numpy.arange(4).sum())"
    )
    with broker(root, image) as addr, socket.socket(socket.AF_UNIX) as client:
        client.settimeout(190)
        client.connect(str(addr))
        with client.makefile("rwb") as f:
            f.write(json.dumps({"code": code}).encode() + b"\n")
            f.flush()
            receipt = json.loads(f.readline(32768))
    if receipt.get("output", "").strip() != "Code Output:\nFORMAL-CONTROL 24 6":
        raise RuntimeError("Formal sandbox CPU control failed: " + repr(receipt))
    target = root / "protocol/formal-sandbox-cpu.json"
    temp = target.with_suffix(".pending")
    temp.write_text(json.dumps(dict(profile="per-call-docker-cpu", image_id=image,
                                    isolation_checked=True, arithmetic_checked=True), indent=2) + "\n")
    temp.replace(target)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(strict=True), sys.argv[2])
