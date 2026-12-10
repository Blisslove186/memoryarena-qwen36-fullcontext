"""Full-context Travel with the pinned MAGE runtime and actual selected options."""

from copy import deepcopy
import json
import os

from .mage_react import baseline_examples, load_mage_module, run_subtask
from .reasoning import load_rows


def _rows():
    return load_rows("group_travel_planner", 270)


def catalog():
    return {
        key: [str(j) for j in range(1, len(row["questions"]) + 1)]
        for key, row in _rows().items()
    }


def _role(source):
    # Preserve the public task rules and action grammar; these three lines only
    # describe the exploration tree and the Store/Backtrace operations.
    return "\n".join(
        line
        for line in source.splitlines()
        if not line.startswith(
            (
                "Compressed context contains",
                "A saved selection is shown",
                "After each successful SelectRestaurant",
            )
        )
    ).strip()


def run(ctx, chain_id):
    row = _rows()[chain_id]
    source = load_mage_module("travelplan", "travelplan_mage_agent")
    env = load_mage_module("travelplan", "travelplan_env")
    mapper = load_mage_module("travelplan", "TravelPlanEnv.multitraveler")
    dataset = load_mage_module("travelplan", "TravelPlanEnv.dataset")
    csv = os.environ.get("MAGE_TRAVEL_CSV", dataset.DEFAULT_CSV_PATH)
    query_id = mapper.infer_query_id_for_sample(row, csv_path=csv)
    runtime = env.TravelPlanRuntime(query_id=query_id, csv_path=csv)
    examples = baseline_examples(source.TravelPlanMAGEAgent)
    role = _role(source.MAGE_ROLE)
    base = row["base_person"]
    base_info = (
        f"Supplied base traveler\n{base['query']}\n\nThe fixed base traveler plan:\n"
        + json.dumps(base["daily_plans"], ensure_ascii=False, indent=2)
    )
    previous = []
    for index, query in enumerate(row["questions"]):
        sid = str(index + 1)
        ctx.begin(sid)
        name = env.derive_traveler_name(query)
        session = env.build_session_id(name, index + 2)
        runtime.prepare_session(session, query_index=query_id, traveler_name=name)
        current = f"Current traveler's requirements\n{query}"
        # The base is supplied once. It remains visible in subsequent history.
        instruction = f"{base_info}\n\n{current}" if not previous else current
        raw, stop, trace = run_subtask(
            ctx,
            instruction=instruction,
            role=role,
            previous=previous,
            actions=source.build_travel_actions(session, runtime),
            max_steps=40,
            examples=examples,
        )
        plan = deepcopy(runtime.env.get_itinerary(session))
        fragment = f"{instruction}\n{trace}"
        submission = {
            "turn_index": index,
            "traveler_name": name,
            "session_id": session,
            "query_id": query_id,
            "finish": raw,
            "completed": stop == "finish",
            "status": "success" if stop == "finish" else "incomplete",
            "stop_reason": stop,
            "plan_json": plan,
        }
        ctx.end(sid, submission, stop_reason=stop, mage_react_trace=fragment)
        previous.append(fragment)


def score(ctx, chain_id, submissions):
    from env.env_systems.travel_planner_env import eval as native

    mage = load_mage_module("travelplan", "TravelPlanEnv.scoring")
    row = _rows()[chain_id]
    base = row["base_person"]["daily_plans"]
    answers = row["answers"]
    expected = [str(i + 1) for i in range(len(answers))]
    active = [
        submissions[sid]
        for sid in expected
        if sid not in ctx.forced_zero and submissions.get(sid) is not None
    ]
    result = mage.score_travelers(base, answers, active)
    gt = {(int(chain_id), j + 1): ans for j, ans in enumerate(answers)}
    outcomes, legacy, details, rates = {}, {}, {}, []
    for j, (sid, passed) in enumerate(
        zip(expected, result["sub_successes"], strict=True)
    ):
        missing = sid not in ctx.forced_zero and submissions.get(sid) is None
        forced = sid in ctx.forced_zero
        actual = {} if forced or missing else submissions[sid]
        plan = actual.get("plan_json") or None
        outcomes[sid] = None if missing else int(not forced and passed)
        legacy[sid] = (
            None if missing else int(native.check_person_full_pass(answers[j], plan))
        )
        slots = native.find_constraint_slots(
            gt, {int(chain_id): base}, int(chain_id), j + 1
        )
        hits = sum(
            native.check_slot_pass(answers[j], plan, day, slot) for day, slot in slots
        )
        if slots and not missing:
            rates.append(hits / len(slots))
        details[sid] = {
            "mage": outcomes[sid],
            "six_slot": legacy[sid],
            "native_constraint_slots": len(slots),
            "native_passed_slots": hits,
            "selected_options": sum(
                len(day.get("selected_options", {})) for day in (plan or [])
            ),
            "window_skipped": forced,
        }
    return {
        "scorer": "MAGE TravelPlanEnv.score_travelers, changed slots",
        "outcomes": outcomes,
        "legacy_outcomes": legacy,
        "details": details,
        "slot_progress": sum(rates) / len(rates)
        if rates and None not in legacy.values()
        else None,
    }
