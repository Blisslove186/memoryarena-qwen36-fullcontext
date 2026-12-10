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
        # The public Travel task supplies the same base plan to every traveler.
        instruction = f"{base_info}\n\n{current}"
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
        # The next task supplies the base again, as the public Travel actor does.
        # Carry every prior traveler's own query and action/observation chain.
        fragment = f"{current}\n{trace}"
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
    mage = load_mage_module("travelplan", "TravelPlanEnv.scoring")
    row = _rows()[chain_id]
    base = row["base_person"]["daily_plans"]
    answers = row["answers"]
    expected = [str(i + 1) for i in range(len(answers))]
    active = [
        submissions[sid]
        for sid in expected
        if submissions.get(sid) is not None
    ]
    result = mage.score_travelers(base, answers, active)
    outcomes = {}
    for sid, passed in zip(expected, result["sub_successes"], strict=True):
        outcomes[sid] = None if submissions.get(sid) is None else int(passed)
    return {
        "scorer": "MAGE TravelPlanEnv.score_travelers, changed slots",
        "outcomes": outcomes,
        # Pinned scorer returns the actual plans it evaluated (including any
        # partially selected plan). Actor submissions keep the unmodified state.
        "answer_pairs": dict(zip(expected, result["answer_pairs"], strict=True)),
    }
