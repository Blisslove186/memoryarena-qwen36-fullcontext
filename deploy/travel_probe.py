"""Exercise the pinned native Travel tools and scorer without a model service."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from full_context.adapters import travel
from full_context.traces import atomic


def main():
    from env.env_systems.travel_planner_env.data_loader import _convert_row
    from run_travel import format_person_plan

    requests = {
        "CitySearch": {"state": "Alabama"},
        "FlightSearch": {
            "origin": "New York",
            "destination": "Chicago",
            "date": "2022-03-15",
        },
    }
    database = travel._db()
    results = {
        name: travel._visible_call(
            {"function": {"name": name, "arguments": json.dumps(arguments)}},
            database,
        )
        for name, arguments in requests.items()
    }
    if (
        "Montgomery" not in results["CitySearch"]
        or "Flight Number" not in results["FlightSearch"]
    ):
        raise RuntimeError("The native Travel tools did not return the expected data")

    group_id = "109"
    row = _convert_row(travel._groups()[group_id])
    ids = [str(person["round_idx"]) for person in row["questions"]]
    first = format_person_plan(
        row["questions"][0]["name"], row["answers"][0]["daily_plans"]
    )
    submissions = {sid: {"text": "malformed plan"} for sid in ids[:-1]}
    submissions[ids[0]] = {"text": first}
    with TemporaryDirectory() as directory:
        context = SimpleNamespace(directory=Path(directory), forced_zero={ids[-1]})
        scored = travel.score(context, group_id, submissions)
    if len(ids) != 8 or scored["outcomes"] != {sid: int(sid == ids[0]) for sid in ids}:
        raise RuntimeError("The native Travel scorer failed the fixed control")
    atomic(
        Path("/study/protocol/travel-live-control.json"),
        {
            "purpose": "CPU-only native tool and scoring controls; excluded from evaluation",
            "tool_args": requests,
            "results": results,
            "scorer_control": scored,
        },
    )


if __name__ == "__main__":
    main()
