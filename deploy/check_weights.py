"""Verify the pinned local model against Hugging Face's immutable object metadata."""
import argparse
import hashlib
import json
from pathlib import Path

SPEC = Path(__file__).with_name("model-files.json")


def check(directory, spec, previous=None):
    fingerprint = {}
    for name, expected in spec["files"].items():
        path = directory / name
        stat = path.stat()
        if stat.st_size != expected["bytes"]:
            raise ValueError(f"Unexpected file size: {name}")
        stamp = [stat.st_size, stat.st_mtime_ns]
        if previous is not None:
            if previous.get(name) != stamp:
                raise ValueError(f"Model changed since verification: {name}. Rerun preparation.")
        else:
            git_object = "git_blob_sha1" in expected
            digest = hashlib.sha1() if git_object else hashlib.sha256()
            if git_object:
                digest.update(f"blob {stat.st_size}\0".encode())
            with path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024**2), b""):
                    digest.update(block)
            if digest.hexdigest() != expected["git_blob_sha1" if git_object else "sha256"]:
                raise ValueError(f"Model object does not match the fixed revision: {name}")
        fingerprint[name] = stamp
    return fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("receipt", type=Path)
    a = p.parse_args()
    spec = json.loads(SPEC.read_bytes())
    if a.receipt.exists():
        previous = json.loads(a.receipt.read_bytes())
        if previous["revision"] == spec["revision"]:
            try:
                check(a.directory, spec, previous["files"])
            except (OSError, ValueError):
                pass
            else:
                return
    record = {"revision": spec["revision"], "files": check(a.directory, spec)}
    tmp = a.receipt.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(a.receipt)


if __name__ == "__main__":
    main()
