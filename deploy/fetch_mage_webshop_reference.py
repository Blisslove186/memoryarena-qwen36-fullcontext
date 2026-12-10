"""Download and verify the Python block from the authors' GitHub comment."""

import argparse
import json
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen


def fetch(output):
    from full_context.adapters.mage_webshop_source import COMMENT_ID, verify_reference

    if output.is_file():
        verify_reference(output.read_bytes())
        return
    request = Request(
        f"https://api.github.com/repos/Komorebi660/MAGE/issues/comments/{COMMENT_ID}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": "MemoryArena-Full-Context",
        },
    )
    with urlopen(request, timeout=60) as response:
        comment = json.load(response)
    if comment.get("id") != COMMENT_ID or comment["user"]["login"] != "Komorebi660":
        raise ValueError("Unexpected reference comment identity")
    blocks = re.findall(
        r"^ *```python[ \t]*\n(.*?)\n *```[ \t]*$",
        comment["body"].replace("\r\n", "\n"),
        re.MULTILINE | re.DOTALL,
    )
    if len(blocks) != 1:
        raise ValueError("Expected one Python reference block")
    raw = (blocks[0] + "\n").encode("utf-8")
    verify_reference(raw)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(".pending")
    temp.write_bytes(raw)
    temp.replace(output)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "code"), str(root)]
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("output", type=Path)
    fetch(args.parse_args().output)
