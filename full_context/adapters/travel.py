"""Full-history adapter for the pinned MemoryArena group travel runner."""

from functools import lru_cache
import json
import os
from pathlib import Path
from threading import Lock


@lru_cache(maxsize=1)
def _groups():
    path = Path(os.environ["MEMORYARENA_TASK_ROOT"]) / "group_travel_planner/data.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    groups = {str(row["id"]): row for row in rows}
    if len(groups) != len(rows) or any(
        len(r["questions"]) != len(r["answers"]) for r in rows
    ):
        raise ValueError("Duplicate travel IDs or unequal question and answer counts")
    return groups


def catalog():
    return {
        key: [str(i) for i in range(1, len(row["questions"]) + 1)]
        for key, row in _groups().items()
    }


_db_lock = Lock()


@lru_cache(maxsize=1)
def _db():
    from env.env_systems.travel_planner_env.tool_executor import ToolExecutor

    return ToolExecutor(db_path=os.environ.get("MEMORYARENA_TRAVEL_DB"))


def _visible_call(tool, executor):
    function = tool["function"]
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        return f"Error: invalid JSON arguments for {function['name']}"
    if not isinstance(args, dict):
        return f"Error: expected object arguments for {function['name']}"
    return executor.execute(function["name"], args)


def run(ctx, chain_id):
    from run_travel import format_person_plan
    from env.env_systems.travel_planner_env.data_loader import _convert_row
    from env.env_systems.travel_planner_env.prompts import (
        AGENT_SYSTEM_PROMPT,
        BASE_PERSON_TEMPLATE,
        AGENT_USER_PROMPT_TEMPLATE,
    )
    from env.env_systems.travel_planner_env.tool_schemas import TOOLS

    with _db_lock:
        executor = _db()
    row = _convert_row(_groups()[chain_id])
    ctx.event("travel_configuration", judgement_mode="none")
    ctx.messages.append({"role": "system", "content": AGENT_SYSTEM_PROMPT})
    base = row["base_person"]
    ctx.messages.append(
        {
            "role": "user",
            "content": BASE_PERSON_TEMPLATE.format(
                base_name=base["name"],
                base_query=base["query"],
                base_plan=format_person_plan(base["name"], base["daily_plans"]),
            ),
        }
    )

    for person in row["questions"]:
        sid = str(person["round_idx"])
        ctx.begin(sid)
        ctx.messages.append(
            {
                "role": "user",
                "content": AGENT_USER_PROMPT_TEMPLATE.format(
                    name=person["name"], query=person["query"]
                ),
            }
        )
        answer = ""
        stop = "step_limit"
        for _ in range(40):
            message = ctx.ask(ctx.messages, tools=TOOLS)
            ctx.messages.append(message)
            calls = message.get("tool_calls") or []
            if not calls:
                answer = message.get("content") or ""
                stop = "submitted" if answer.strip() else "empty_answer"
                if not answer.strip() and getattr(ctx, "last_finish_reason", None) == "length":
                    stop = "length"
                break
            for call in calls:
                result = _visible_call(call, executor)
                ctx.messages.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": result}
                )
                ctx.event("travel_tool", tool_call=call, observation=result)
        ctx.end(sid, {"text": answer, "stop": stop})


def score(ctx, chain_id, submissions):
    from run_travel import format_person_plan, parse_all_plans
    from env.env_systems.travel_planner_env.combination import parse_plan_text
    from env.env_systems.travel_planner_env.data_loader import _convert_row
    from env.env_systems.travel_planner_env import eval as official

    row = _convert_row(_groups()[chain_id])
    key = row["id"]
    gt = {(key, p["round_idx"]): p["daily_plans"] for p in row["answers"]}
    base = {key: row["base_person"]["daily_plans"]}
    # The official runner scores the last named block across the whole group.
    # Keep the submitted texts in the actor artifact; this is offline parsing.
    texts = [format_person_plan(row["base_person"]["name"], base[key])]
    for q in row["questions"]:
        sid = str(q["round_idx"])
        if sid not in submissions and sid not in ctx.forced_zero:
            raise ValueError(f"Missing travel submission for {chain_id}/{sid}")
        if sid not in ctx.forced_zero:
            texts.append((submissions[sid] or {}).get("text", ""))
    final_plans = parse_all_plans("\n\n".join(texts), row["questions"])
    persons, rates, outcomes, details = [], [], {}, {}
    for q, final in zip(row["questions"], final_plans, strict=True):
        index, name = q["round_idx"], q["name"]
        sid = str(index)
        text = (submissions.get(sid) or {}).get("text", "")
        plan = parse_plan_text(final["result"]) if sid not in ctx.forced_zero else None
        persons.append(
            {"person_idx": index, "name": name, "query": q["query"], "plan": plan}
        )
        gold = gt[key, index]
        outcomes[sid] = int(official.check_person_full_pass(gold, plan))
        slots = official.find_constraint_slots(gt, base, key, index)
        passed = sum(
            official.check_slot_pass(gold, plan, day, slot) for day, slot in slots
        )
        if slots:
            rates.append(passed / len(slots))
        if sid in ctx.forced_zero:
            parse_status = "window_skipped"
        elif plan:
            parse_status = "parsed"
        elif not text:
            parse_status = (submissions.get(sid) or {}).get("stop", "empty_answer")
        else:
            parse_status = "invalid_plan_format"
        own_block = parse_all_plans(text, [q])[0]["result"]
        own_plan = parse_plan_text(own_block) if sid not in ctx.forced_zero else None
        details[sid] = {
            "parse_status": parse_status,
            "passed_constraint_slots": passed,
            "total_constraint_slots": len(slots),
            "own_turn_full_pass": int(official.check_person_full_pass(gold, own_plan)),
            "final_plan_differs_from_own_turn": plan != own_plan,
        }
    native = {"id": key, "persons": persons}
    (ctx.directory / "travel_submission.jsonl").write_text(
        json.dumps(native, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {
        "scorer": "MemoryArena travel native six-slot evaluator",
        "outcomes": outcomes,
        "chain_success": int(all(outcomes.values())),
        "slot_progress": sum(rates) / len(rates) if rates else None,
        "details": details,
    }
