"""Download pinned resources and retain completed ranges across interrupted preparation."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess


BASE = Path("/study")
GROUPS = (
    "tasks", "shop", "search-queries", "formal", "mage-search-index",
    "mage-travel", "mage-embedding", "mage-jdk",
)
RANGE_SIZE = 32 * 1024**2
LARGE_FILE = 128 * 1024**2
WORKERS = 8
REFERENCE_SHA256 = "30f47bc2b28652c9a62611cc66713688fb45fd6dae97bff80c14df7fcce304a0"


def digest(path, spec):
    if "sha256" in spec:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]
    checksum = hashlib.sha1()
    checksum.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            checksum.update(block)
    return checksum.hexdigest() == spec["git_oid"]


def verified(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and digest(path, spec)


def download_small(target, spec):
    part = target.with_suffix(target.suffix + ".part")
    for _ in range(3):
        result = subprocess.run([
            "curl", "-fsSL", "--connect-timeout", "20", "--max-time", "300",
            "--retry", "2", "-o", str(part), spec["url"],
        ])
        if not result.returncode and verified(part, spec):
            part.replace(target)
            return
    raise RuntimeError(f"Failed to download and verify {target}")


def download_range(destination, first, last, spec):
    size = last - first + 1
    if destination.is_file() and destination.stat().st_size == size:
        return
    temporary = destination.with_suffix(".partial")
    header = destination.with_suffix(".headers")
    for attempt in range(3):
        # Encode the range in the cache key as well as the HTTP header. This
        # avoids reusing the same redirected response for different chunks.
        source = spec.get("mirror", spec["url"]) if attempt < 2 else spec["url"]
        url = f"{source}?asset_range={first}-{last}&attempt={attempt}"
        result = subprocess.run([
            "curl", "-fsSL", "--connect-timeout", "20", "--max-time", "240",
            "--limit-rate", "3M",
            "--max-filesize", str(size), "-D", str(header), "-H", "Accept-Encoding: identity",
            "--range", f"{first}-{last}", "-o", str(temporary), url,
        ])
        if result.returncode or not temporary.is_file():
            continue
        ranges = re.findall(r"(?im)^content-range: *bytes (\d+)-(\d+)/(\d+)", header.read_text(errors="replace"))
        if ranges and tuple(map(int, ranges[-1])) == (first, last, spec["bytes"]) and temporary.stat().st_size == size:
            temporary.replace(destination)
            header.unlink()
            return
    raise RuntimeError(f"Failed verified range {first}-{last} for {destination.parent.name}")


def range_plan(target, spec):
    prefix = target.with_suffix(target.suffix + ".part")
    if prefix.is_file() and prefix.stat().st_size >= spec["bytes"]:
        if verified(prefix, spec):
            prefix.replace(target)
            return None
        prefix.unlink()
    # Keep complete chunks from the older single-stream downloader.
    start = prefix.stat().st_size // RANGE_SIZE * RANGE_SIZE if prefix.is_file() else 0
    staging = target.with_suffix(target.suffix + ".ranges")
    staging.mkdir(exist_ok=True)
    parts = []
    for first in range(start, spec["bytes"], RANGE_SIZE):
        last = min(spec["bytes"] - 1, first + RANGE_SIZE - 1)
        parts.append((staging / f"{first}-{last}", first, last, spec))
    return prefix, parts


def assemble(target, prefix, parts, spec):
    temporary = target.with_suffix(target.suffix + ".pending")
    with temporary.open("wb") as stream:
        if prefix.is_file():
            with prefix.open("rb") as source:
                remaining = parts[0][1]
                while remaining:
                    data = source.read(min(remaining, 4 * 1024**2))
                    if not data:
                        raise RuntimeError(f"Cached prefix truncated for {target}")
                    stream.write(data)
                    remaining -= len(data)
        for source, *_ in parts:
            with source.open("rb") as block:
                shutil.copyfileobj(block, stream, length=4 * 1024**2)
    if not verified(temporary, spec):
        temporary.unlink()
        # An old monolithic partial has no independently verified ranges. Drop
        # only that prefix on mismatch so the next run starts at byte zero.
        if prefix.is_file():
            prefix.unlink()
        else:
            for part, *_ in parts:
                part.unlink()
        raise RuntimeError(f"Pinned checksum mismatch after assembling {target}")
    temporary.replace(target)
    if prefix.is_file():
        prefix.unlink()
    for part, *_ in parts:
        part.unlink()


def main():
    objects = []
    references = BASE / "assets/search-runtime/references.jsonl"
    cached_references = references.is_file() and digest(references, {"sha256": REFERENCE_SHA256})
    for group in GROUPS:
        if group == "search-queries" and cached_references:
            print("Reusing the verified 221 BrowseComp scoring references", flush=True)
            continue
        manifest = BASE / "deploy/assets" / f"{group}.json"
        for spec in json.loads(manifest.read_bytes())["items"]:
            target = BASE / "assets" / group / spec["member"]
            target.parent.mkdir(parents=True, exist_ok=True)
            objects.append((target, spec))
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        small, large = [], []
        for target, spec in sorted(objects, key=lambda item: item[1]["bytes"]):
            if verified(target, spec):
                continue
            if spec["bytes"] < LARGE_FILE:
                small.append((target, spec, pool.submit(download_small, target, spec)))
                continue
            plan = range_plan(target, spec)
            if plan is not None:
                prefix, parts = plan
                jobs = [pool.submit(download_range, *part) for part in parts]
                large.append((target, spec, prefix, parts, jobs))
        for target, spec, job in small:
            job.result()
            print("OK", target.relative_to(BASE), spec["bytes"], flush=True)
        for target, spec, prefix, parts, jobs in large:
            for job in jobs:
                job.result()
            assemble(target, prefix, parts, spec)
            print("OK", target.relative_to(BASE), spec["bytes"], flush=True)
    (BASE / "assets/.verified").write_text(f"{len(objects)} validated upstream objects\n")


if __name__ == "__main__":
    main()
