"""CPU controls for MAGE Travel's 1-based query mapping, real selections and scores."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from full_context.adapters import travel_mage
from full_context.adapters.mage_react import load_mage_module
from full_context.traces import atomic


def verify():
    env = load_mage_module("travelplan", "travelplan_env")
    mapping = load_mage_module("travelplan", "TravelPlanEnv.multitraveler")
    rows = travel_mage._rows()
    csv = os.environ["MAGE_TRAVEL_CSV"]
    ids = {key: mapping.infer_query_id_for_sample(row, csv_path=csv) for key, row in rows.items()}
    if len(ids) != 270:
        raise RuntimeError("Incorrect Travel group count")
    gid = "109"
    row = rows[gid]
    runtime = env.TravelPlanRuntime(query_id=ids[gid], csv_path=csv)
    runtime.prepare_session("probe-one", query_index=ids[gid], traveler_name="Probe")
    city = runtime.env.get_query_context()["dest"]
    hotels = runtime.search_hotels(city=city, session_id="probe-one")["result"]["records"]
    restaurants = runtime.search_restaurants(city=city, session_id="probe-one")["result"]["records"]
    runtime.select_restaurant(option_id=restaurants[0]["option_id"], day=1, slot_type="dinner", session_id="probe-one")
    runtime.select_hotel(option_id=hotels[0]["option_id"], day=1, session_id="probe-one")
    if not runtime.env.get_itinerary("probe-one")[0]["selected_options"]:
        raise RuntimeError("TravelPlanRuntime did not apply selections")
    runtime.prepare_session("probe-two", query_index=ids[gid], traveler_name="Second")
    if runtime.env.get_itinerary("probe-two")[0]["selected_options"]:
        raise RuntimeError("Traveler sessions leaked")
    supplied = {
        str(i + 1): {"turn_index": i, "completed": True, "plan_json": plan}
        for i, plan in enumerate(row["answers"])
    }
    with TemporaryDirectory() as td:
        ctx = SimpleNamespace(directory=Path(td), forced_zero=set())
        positive = travel_mage.score(ctx, gid, supplied)
        if set(positive["outcomes"].values()) != {1} or set(positive["legacy_outcomes"].values()) != {1}:
            raise RuntimeError("Reference plans failed the two Travel score controls")
        sid = next(iter(supplied))
        submitted = dict(supplied)
        del submitted[sid]
        if travel_mage.score(ctx, gid, submitted)["outcomes"][sid] is not None:
            raise RuntimeError("Unscored submission was not preserved")
        ctx.forced_zero.add(sid)
        if travel_mage.score(ctx, gid, submitted)["outcomes"][sid] != 0:
            raise RuntimeError("Forced window termination lost its zero")
        empty = {s: {**v, "plan_json": [], "completed": False} for s, v in supplied.items()}
        scored = travel_mage.score(SimpleNamespace(directory=Path(td), forced_zero=set()), gid, empty)
        if 0 not in scored["outcomes"].values():
            raise RuntimeError("Incomplete plans unexpectedly passed every Travel member")
    return {"protocol": "mage-travel-v3", "groups_mapped": len(ids), "sample_id": gid,
            "csv_row": ids[gid], "queries_returned_options": True, "separate_sessions": True,
            "positive": positive["outcomes"], "empty": scored["outcomes"], "forced_zero": True,
            "missing_unscored": True}


if __name__ == "__main__":
    atomic(Path("/study/protocol/travel-live-control.json"), verify())
