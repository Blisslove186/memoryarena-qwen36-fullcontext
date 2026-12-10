"""Stage the pinned MAGE Flask app, verified data and its full Lucene index."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
from tempfile import TemporaryDirectory

STUDY = Path("/study")
REVISION = "868e36bd3bdb378250f2f7457af5960193c9598c"
PRODUCT_REVISION = "ce990fff5aee388db2706f07820c578ab68e0453"
APP = "benchmark/webshop/WebShopEnv"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def full_index_command(upstream_script, interpreter):
    commands = (
        upstream_script.read_text(encoding="utf8").replace("\\\n", " ").splitlines()
    )
    for command in commands:
        tokens = shlex.split(command)
        if "--index" in tokens and tokens[tokens.index("--index") + 1] == "indexes":
            expected = [
                "python",
                "-m",
                "pyserini.index.lucene",
                "--collection",
                "JsonCollection",
                "--input",
                "resources",
                "--index",
                "indexes",
                "--generator",
                "DefaultLuceneDocumentGenerator",
                "--threads",
                "1",
                "--storePositions",
                "--storeDocvectors",
                "--storeRaw",
            ]
            if tokens != expected:
                raise ValueError("Pinned full-index command changed")
            return [str(interpreter), *tokens[1:]]
    raise ValueError("Full-catalog index recipe missing")


def index_catalogue(command, engine):
    """Read the pinned indexer's final counters while streaming its full log."""
    counts = {}
    keys = {"indexed", "unindexable", "empty", "skipped", "errors"}
    with subprocess.Popen(
        command, cwd=engine, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf8", errors="replace",
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            match = re.search(r" - (indexed|unindexable|empty|skipped|errors): +([\d,]+)\s*$", line)
            if match:
                counts[match[1]] = int(match[2].replace(",", ""))
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    if set(counts) != keys:
        raise RuntimeError(f"Missing final Lucene index counters: {counts}")
    return counts


def check_index_counts(counts, converted):
    # Upstream Anserini deliberately omits empty documents. The converted input
    # size must agree with the sum of actual indexed and skipped-empty entries.
    if (
        counts["indexed"] <= 1_000_000
        or any(counts[k] for k in ("unindexable", "skipped", "errors"))
        or counts["indexed"] + counts["empty"] != converted
    ):
        raise RuntimeError(f"Converted WebShop records do not match index counters: {converted}, {counts}")


def build():
    repo = Path(os.environ["MAGE_ROOT"])
    source = repo / APP
    dest = Path(os.environ["MAGE_WEBSHOP_ENV"])
    service = Path(os.environ["MEMORYARENA_SHOP_SERVICE_PYTHON"])
    if (repo / ".ready").read_text().strip() != REVISION:
        raise ValueError("Unverified MAGE checkout")
    products = json.loads((STUDY / "deploy/assets/shop.json").read_bytes())
    if products["revision"] != PRODUCT_REVISION:
        raise ValueError("Unexpected WebShop product database")
    expected_files = {
        p.relative_to(source).as_posix(): digest(p)
        for part in ("web_agent_site", "search_engine")
        for p in sorted((source / part).rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }
    spec = {
        "mage_revision": REVISION,
        "product_revision": PRODUCT_REVISION,
        "shop_manifest_sha256": digest(STUDY / "deploy/assets/shop.json"),
        "task_data_sha256": digest(STUDY / "assets/tasks/bundled_shopping/data.jsonl"),
        "source_sha256": expected_files,
    }
    if dest.exists():
        receipt = json.loads((dest / "build.json").read_bytes())
        if receipt["inputs"] != spec:
            raise RuntimeError(
                f"Existing build differs: select a fresh STUDY_ROOT for {dest}"
            )
        for rel, sha in {**expected_files, **receipt["index_sha256"]}.items():
            if digest(dest / rel) != sha:
                raise RuntimeError(f"Changed WebShop artifact: {rel}")
        return
    with TemporaryDirectory(dir=dest.parent, prefix=".building-mage-webshop-") as tmp:
        stage = Path(tmp) / "WebShopEnv"
        for part in ("web_agent_site", "search_engine"):
            shutil.copytree(
                source / part,
                stage / part,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        data = stage / "data"
        data.mkdir()
        for p in products["items"]:
            path = STUDY / "assets/shop" / p["member"]
            if path.stat().st_size != p["bytes"]:
                raise ValueError(f"Product file has unexpected size: {path}")
            (data / path.name).symlink_to(path)
        (data / "data.jsonl").symlink_to(
            STUDY / "assets/tasks/bundled_shopping/data.jsonl"
        )
        engine = stage / "search_engine"
        # The original converter emits all four document sets. Only the uncapped index is queried.
        for name in ("resources", "resources_100", "resources_1k", "resources_100k"):
            (engine / name).mkdir(exist_ok=True)
        subprocess.run(
            [str(service), "convert_product_file_format.py"], cwd=engine, check=True
        )
        command = full_index_command(engine / "run_indexing.sh", service)
        counters = index_catalogue(command, engine)
        with (engine / "resources/documents.jsonl").open("rb") as f:
            converted = sum(1 for _ in f)
        check_index_counts(counters, converted)
        # Verify that Pyserini opens the same Lucene commit reported by Anserini.
        check = (
            "import sys; from pyserini.search.lucene import LuceneSearcher; "
            "s=LuceneSearcher(sys.argv[1]); assert s.num_docs == int(sys.argv[2])"
        )
        subprocess.run(
            [str(service), "-c", check, str(engine / "indexes"), str(counters["indexed"])],
            check=True,
        )
        index = {
            p.relative_to(stage).as_posix(): digest(p)
            for p in sorted((engine / "indexes").glob("*"))
            if p.is_file() and p.name != "write.lock"
        }
        if not any(Path(i).name.startswith("segments_") for i in index):
            raise RuntimeError("Committed Lucene index not found")
        receipt = {
            "inputs": spec,
            "documents": counters["indexed"],
            "converted_documents": converted,
            "lucene_counters": counters,
            "index_sha256": index,
            "pyserini_args": command[1:],
            "document_converter": "search_engine/convert_product_file_format.py",
        }
        (stage / "build.json").write_text(
            json.dumps(receipt, indent=2) + "\n", encoding="utf8"
        )
        for name in ("resources", "resources_100", "resources_1k", "resources_100k"):
            (engine / name / "documents.jsonl").unlink()
        stage.rename(dest)


if __name__ == "__main__":
    build()
