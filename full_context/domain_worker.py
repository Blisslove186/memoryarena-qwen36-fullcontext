"""Run Shopping under its own dependency set while the parent holds the run lock."""

import json
import sys
from pathlib import Path
from .manifest import freeze
from .runner import run_domain

if __name__ == "__main__":
    job = json.load(sys.stdin)
    if job["name"] != "shopping" or job["de"] != freeze()["domains"]["shopping"]:
        raise ValueError("invalid frozen Shopping job")
    job["output"] = Path(job["output"])
    run_domain(**job)
