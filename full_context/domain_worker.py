"""Run a domain in its isolated dependency environment under the parent run lock."""

import json
import sys
from pathlib import Path
from .manifest import freeze
from .runner import run_domain

if __name__ == "__main__":
    job = json.load(sys.stdin)
    domain = job["name"]
    if domain not in ("shopping", "search") or job["de"] != freeze()["domains"][domain]:
        raise ValueError("invalid frozen domain job")
    job["output"] = Path(job["output"])
    run_domain(**job)
