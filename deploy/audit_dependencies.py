"""Read-only version comparison for the three isolated Full Context runtimes.

Run after deployment, inside its Docker image, with deploy/runtime.sh sourced.
This records package/version evidence; it does not install software or start a GPU.
"""

import argparse
import collections
import hashlib
import importlib.metadata as md
import json
import os
from pathlib import Path
import platform
import re
import shutil
import sqlite3
import subprocess
import sys


MAGE = "868e36bd3bdb378250f2f7457af5960193c9598c"
ARENA = "6cd9de14b71915e39ac742a20dc33785e14b6aab"
BASE = {
    "mage": f"https://github.com/Komorebi660/MAGE/blob/{MAGE}/",
    "arena": f"https://github.com/ZexueHe/MemoryArena/blob/{ARENA}/",
}
SPECS = {
    "mage_shop_setup": ("mage", "benchmark/webshop/WebShopEnv/setup.sh"),
    "mage_shop": ("mage", "benchmark/webshop/WebShopEnv/requirements.txt"),
    "mage": ("mage", "requirements.txt"),
    "install": ("mage", "README.md"),
    "package": ("mage", "setup.py"),
    "shopping": ("arena", "env/env_systems/web_shopping_env/requirements-shopping.txt"),
    "shopping_setup": ("arena", "setup_web_shopping.md"),
    "travel": ("arena", "env/env_systems/travel_planner_env/requirements.txt"),
    "search": ("arena", "env/env_systems/web_search_env/requirements.txt"),
    "reasoning": ("arena", "env/env_systems/formal_reasoning_env/environment.yml"),
}
# Files are small, stable at both revs. Filled from the actual pinned snapshots.
DIGESTS = {
    "mage_shop_setup": "0048563e1be018cc2038b1bb4c2d5070f53c4f78ce266c7d4d149e112c11c65f",
    "mage_shop": "2afa4a94e35b8c42a68366850a5f9b59dd6967b6281c33f470e75360968a7c23",
    "mage": "88480e461a4a8713f4ea2dd56debb691daa990782a705ec1c100bdafa519241a",
    "install": "ee2bb1e725df6654edaf68a5fb6217db137ce2d8cc651345063114c76234acf9",
    "package": "a263f400955656ccf6a5e55babaf75cf5b68790e8eb9ad3384a5df2a445ebd7e",
    "shopping": "421e79112b041a801f92799f672c492cc5d0ee02e4aa79d76a810690b76c92eb",
    "shopping_setup": "39a359a7ed52ffaa56c4f96a95ae3c118881b82a23d918e1ef07d50d80e9371f",
    "travel": "d4bd74c0da592d5df5336f742f597286be63e6956338991ca62c34178c1ca0af",
    "search": "e49de572289bc6f0d49a6a2849af81c8ce3ab74e09c31f501fcb55ee64256e45",
    "reasoning": "4838d2a13e3e44581680940347f1142cacfe0fad6e67401f052ab36e773daa34",
}


def normalized_bytes(p):
    return p.read_bytes().replace(b"\r\n", b"\n")


def slug(name):
    return re.sub(r"[-_.]+", "-", str(name)).lower()


def describe_tool(cmd):
    executable = shutil.which(cmd)
    if not executable:
        return {"path": None, "version_output": None}
    proc = subprocess.run(
        [executable, "-version"],
        capture_output=True,
        text=True,
        timeout=8,
        errors="replace",
    )
    return {
        "path": executable,
        "exit_code": proc.returncode,
        "version_output": (proc.stdout + proc.stderr).strip().splitlines()[:3],
    }


def probe():
    # All interpreters can execute this part using only the standard library.
    noms = {
        slug(d.metadata["Name"]) for d in md.distributions() if d.metadata.get("Name")
    }
    packages = {}
    for name in sorted(noms):
        dist = md.distribution(name)
        packages[name] = {
            "version": dist.version,
            "location": str(dist.locate_file("")),
        }
    fts, error = False, None
    try:
        with sqlite3.connect(":memory:") as c:
            c.execute("create virtual table probe using fts5(body)")
            c.execute("insert into probe(body) values ('active retrieval')")
            fts = (
                c.execute(
                    "select bm25(probe) from probe where probe match 'retrieval'"
                ).fetchone()[0]
                < 0
            )
    except sqlite3.Error as exc:
        error = str(exc)
    return {
        "executable": sys.executable,
        "python": platform.python_version(),
        "prefix": sys.prefix,
        "platform": platform.platform(),
        "sqlite": sqlite3.sqlite_version,
        "sqlite_fts5_bm25": fts,
        "fts5_error": error,
        "java": describe_tool("java"),
        "javac": describe_tool("javac"),
        "distributions": packages,
    }


# Groups explicitly used on the selected domain path. Remaining requirements
# are retained with an inactive or ancillary flag; their absence is not an error.
SHOP = set(
    "beautifulsoup4 cleantext fastapi flask gym numpy pydantic pyserini spacy thefuzz tqdm uvicorn pyyaml".split()
)
TRAVEL = set("openai requests datasets numpy pandas pydantic".split())
FORMAL = set(
    "openai requests pydantic numpy datasets tokenizers pandas pyarrow tiktoken sympy".split()
)
SEARCH = set("openai transformers numpy tqdm".split())
DENSE = set("faiss-cpu openai numpy tqdm".split())


def rows(sources):
    from packaging.requirements import Requirement

    result = []

    def add(source, line, role, spec, scope, importance):
        req = Requirement(spec)
        result.append(
            dict(
                source=source,
                line=line,
                role=role,
                name=slug(req.name),
                requirement=str(req.specifier) or None,
                scope=scope,
                applicability=importance,
            )
        )

    def line_of(source, needle):
        return next(
            i for i, s in enumerate(sources[source].splitlines(), 1) if needle in s
        )

    for role in ["actor", "worker"]:
        add(
            "install",
            line_of("install", "python=3.12"),
            role,
            "python==3.12.*",
            "published shared setup",
            "shared_protocol",
        )
    add(
        "install",
        line_of("install", "vllm==0.20.0"),
        "actor",
        "vllm==0.20.0",
        "model serving",
        "shared_protocol",
    )
    add(
        "package",
        line_of("package", "python_requires="),
        "worker",
        "python>=3.10",
        "MAGE package minimum (README uses Python 3.12)",
        "compatibility_reference",
    )
    group = "core"
    for i, line in enumerate(sources["mage"].splitlines(), 1):
        if line.lstrip().startswith("#"):
            group = line.lstrip("# ").strip()
            continue
        if not line.strip():
            continue
        name = slug(Requirement(line.strip()).name)
        kind = "shared_package" if group == "core" else "benchmark_package_reference"
        if name in {"faiss-cpu", "numpy", "pyserini"}:
            kind = "selected_mage_hybrid_search"
        if name in {"sympy", "antlr4-python3-runtime"}:
            kind = "mage_math_package_reference"
        add("mage", i, "search" if kind == "selected_mage_hybrid_search" else "worker", line.strip(), group, kind)
    for scope, chosen, role in (
        ("shopping", SHOP, "shopping"),
        ("travel", TRAVEL, "worker"),
    ):
        for i, line in enumerate(sources[scope].splitlines(), 1):
            spec = line.split("#", 1)[0].strip()
            if not spec:
                continue
            name = slug(Requirement(spec).name)
            add(
                scope,
                i,
                role,
                spec,
                scope,
                "selected_domain_reference"
                if name in chosen
                else "broader_upstream_environment",
            )
    # The MAGE WebShop subproject is a legacy service environment, not the
    # shared Qwen worker. Compare it to the actual service interpreter.
    for i, line in enumerate(sources["mage_shop"].splitlines(), 1):
        spec = line.split("#", 1)[0].strip()
        if spec:
            add(
                "mage_shop",
                i,
                "shopping_service",
                spec,
                "MAGE WebShop server",
                "mage_webshop_server_reference",
            )
    for scope in ("python==3.8.13", "faiss-cpu==1.7.4", "java==11.*"):
        needle = scope.replace("==", "=").replace("java=11.*", "openjdk=11")
        add(
            "mage_shop_setup",
            line_of("mage_shop_setup", needle),
            "shopping_service",
            scope,
            "MAGE WebShop server Conda/Java",
            "mage_webshop_server_reference",
        )
    for i, line in enumerate(sources["shopping"].splitlines(), 1):
        spec = line.split("#", 1)[0].strip()
        if spec and slug(Requirement(spec).name) in SHOP:
            add(
                "shopping",
                i,
                "shopping_service",
                spec,
                "MemoryArena original Shopping service (historical reference)",
                "broader_upstream_environment",
            )
    # The Search file is TOML despite the requirements.txt file name.
    import tomllib

    search = sources["search"]
    for spec in tomllib.loads(search)["project"]["dependencies"]:
        name = slug(Requirement(spec).name)
        line = line_of("search", '"' + spec + '"')
        add(
            "search",
            line,
            "worker",
            spec,
            "official Search dependency list",
            "selected_domain_reference"
            if name in SEARCH
            else "alternative_dense_or_hybrid"
            if name in DENSE | {"pyserini", "tevatron"}
            else "broader_upstream_environment",
        )
    add(
        "search",
        line_of("search", "requires-python"),
        "worker",
        "python>=3.10",
        "official Search",
        "selected_domain_reference",
    )
    for i, line in enumerate(sources["reasoning"].splitlines(), 1):
        spec = line.strip().removeprefix("- ")
        if re.match(r"^[\w.-]+==", spec):
            name = slug(Requirement(spec).name)
            add(
                "reasoning",
                i,
                "worker",
                spec,
                "official combined formal-reasoning conda/pip snapshot",
                "formal_reference"
                if name in FORMAL
                else "broader_upstream_environment",
            )
        elif re.match(r"^(python|libsqlite)=\d", spec):
            name, ver, *_ = spec.split("=")
            add(
                "reasoning",
                i,
                "worker",
                ("sqlite" if name == "libsqlite" else name) + "==" + ver,
                "official formal-reasoning conda component",
                "formal_reference",
            )
    return result


def report(args):
    from packaging.specifiers import SpecifierSet
    from packaging.version import InvalidVersion

    roots = {"mage": Path(args.mage), "arena": Path(args.arena)}
    sources, manifest = {}, {}
    for label, (group, rel) in SPECS.items():
        path = roots[group] / rel
        blob = normalized_bytes(path)
        digest = hashlib.sha256(blob).hexdigest()
        if digest != DIGESTS[label]:
            raise ValueError(
                f"Changed upstream spec: {path}. Expected {DIGESTS[label]} but found {digest}"
            )
        manifest[label] = {"url": BASE[group] + rel, "normalized_sha256": digest}
        sources[label] = blob.decode("utf-8-sig")
    py = {
        "actor": args.actor_python,
        "worker": args.worker_python,
        "search": os.environ.get("MEMORYARENA_SEARCH_PYTHON", "/study/deploy/search-python.sh"),
        "shopping": args.shopping_python,
        "shopping_service": args.shopping_service_python or args.shopping_python,
    }
    live = {}
    for name, path in py.items():
        child_env = os.environ.copy()
        if name == "shopping_service" and args.shopping_service_java_home:
            jdk = str(Path(args.shopping_service_java_home) / "bin")
            child_env["JAVA_HOME"] = args.shopping_service_java_home
            child_env["PATH"] = jdk + os.pathsep + child_env.get("PATH", "")
        try:
            child = subprocess.run(
                [path, "-B", str(Path(__file__).resolve()), "--probe"],
                check=True,
                capture_output=True,
                env=child_env,
                text=True,
                timeout=120,
                errors="replace",
            )
            live[name] = json.loads(child.stdout)
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            live[name] = {"executable": path, "error": str(exc)}
    checks = rows(sources)
    for r in checks:
        meta = live[r["role"]]
        if "error" in meta:
            r.update(status="runtime_unavailable", installed=None)
            continue
        actual = (
            meta[r["name"]]
            if r["name"] in ("python", "sqlite")
            else meta["distributions"].get(r["name"], {}).get("version")
        )
        if r["name"] == "java":
            lines = meta.get("java", {}).get("version_output") or []
            match = re.search(
                r'(?:version\s+")[^0-9]*([0-9]+(?:\.[0-9]+)*)', "\n".join(lines)
            )
            actual = match.group(1) if match else None
        if not actual:
            status = "missing"
        elif not r["requirement"]:
            status = "present_unpinned"
        else:
            try:
                status = (
                    "satisfies"
                    if SpecifierSet(r["requirement"]).contains(actual, prereleases=True)
                    else "different"
                )
            except InvalidVersion:
                status = "uncomparable"
        r.update(installed=actual, status=status)
        r["source_url"] = manifest[r["source"]]["url"] + f"#L{r['line']}"
    jvm_line = next(
        i for i, x in enumerate(sources["install"].splitlines(), 1) if "JDK 21" in x
    )
    runtime_notes = {
        "actor": "vLLM/torch/CUDA must form a wheel-compatible set. MAGE README recommends CUDA 13.0; selected +cu129 wheel is an intentional variant, separate from vLLM's public base version.",
        "travel": "MAGE TravelPlanRuntime builds the task-local catalog from the mapped TravelPlanner train.csv row. The official MemoryArena scorer also evaluates the identical saved plans offline.",
        "shopping": "MAGE WebShopEnv runs the Flask service in a separate interpreter. Its Lucene/Pyserini backend uses a JDK and en_core_web_lg; compare the actual versions here and verify the purchase/reward behavior separately.",
        "search": "Search uses MAGE Pyserini Lucene, NumPy 2, CPU FAISS, and a separate Qwen3-Embedding-8B endpoint. The search wrapper selects JDK21; the Shopping service keeps its original Java.",
        "formal": "MAGE formal tools and rubrics are used with a disposable CPU tool sandbox. The official combined conda lock is a reference snapshot and includes unrelated tools, CUDA and alternative providers. Python3.12 differs from its 3.10.19.",
        "full_context": "No published per-domain Full Context dependency lock was found in the pinned MAGE tree; MAGE package requirements are provenance, not verified dependencies used for its historical Table 3 run.",
    }
    return {
        "upstream_files": manifest,
        "runtimes": live,
        "rows": checks,
        "notes": runtime_notes,
        "counts_by_applicability_and_status": {
            str(k): dict(v)
            for k, v in (
                (
                    tag,
                    collections.Counter(
                        r["status"] for r in checks if r["applicability"] == tag
                    ),
                )
                for tag in sorted({r["applicability"] for r in checks})
            )
        },
        "active_features": {
            "shopping_service_shares_actor_score_interpreter": os.path.abspath(
                py["shopping_service"]
            )
            == os.path.abspath(py["shopping"]),
            "shopping_service_javac": live["shopping_service"].get("javac"),
            "shopping_service_spacy_model": live["shopping_service"]
            .get("distributions", {})
            .get("en-core-web-lg"),
            "sqlite_worker_fts5_smoke": live["worker"].get("sqlite_fts5_bm25"),
            "shopping_jdk_javac": live["shopping"].get("javac"),
            "search_backend": "mage-hybrid",
            "search_java": live["search"].get("java"),
            "mage_hybrid_required_jdk": manifest["install"]["url"] + f"#L{jvm_line}",
            "shopping_setup": manifest["shopping_setup"]["url"],
        },
        "interpretation": "Rows compare published specs independently, including incompatible/unused references. Counts are not readiness percentages. Feature tests and the live GPU qualification are separate.",
    }


def main():
    if sys.argv[1:] == ["--probe"]:
        print(json.dumps(probe()))
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mage", default=os.getenv("MAGE_ROOT", "/workspace/MAGE"))
    p.add_argument(
        "--arena", default=os.getenv("MEMORYARENA_ROOT", "/workspace/MemoryArena")
    )
    p.add_argument("--actor-python", default="/study/envs/actor/bin/python")
    p.add_argument("--worker-python", default="/study/deploy/worker-python.sh")
    p.add_argument(
        "--shopping-python",
        default=os.getenv("MEMORYARENA_SHOP_PYTHON", "/study/envs/bench/bin/python"),
        help="Benchmark-side Shopping actor interaction and scoring interpreter",
    )
    p.add_argument(
        "--shopping-service-python",
        default=os.getenv("MEMORYARENA_SHOP_SERVICE_PYTHON"),
        help="Actual Shopping server interpreter; defaults to the Shopping actor/score interpreter",
    )
    p.add_argument(
        "--shopping-service-java-home",
        default=os.getenv("MEMORYARENA_SHOP_SERVICE_JAVA_HOME"),
        help="JDK exported when launching the isolated service, if different from current shell",
    )
    p.add_argument("--out", default="/study/logs/dependency-alignment.json")
    args = p.parse_args()
    payload = report(args)
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    from tempfile import NamedTemporaryFile

    with NamedTemporaryFile("w", encoding="utf8", dir=dest.parent, delete=False) as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, dest)
    print(
        json.dumps(
            {
                "report": str(dest),
                "rows": len(payload["rows"]),
                "runtime_errors": {
                    k: v["error"]
                    for k, v in payload["runtimes"].items()
                    if "error" in v
                },
                "worker_fts5": payload["active_features"]["sqlite_worker_fts5_smoke"],
            }
        )
    )
    if any("error" in v for v in payload["runtimes"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
