"""Report immutable denominators and separate unresolved infrastructure cases."""

from collections import defaultdict
from statistics import mean


def average(seq):
    return mean(seq) if seq else None


def summarize(domain, expected, results, fully_scored_metric=None):
    successes, tasks, all_scores, per_position = [], [], [], defaultdict(list)
    slots, rewards, searches, tokens, judges, scorers = [], [], [], [], [], set()
    for chain_id, ids in expected.items():
        result = results.get(chain_id, {})
        values = [result.get("outcomes", {}).get(i) for i in ids]
        all_scores.extend(values)
        for pos, value in enumerate(values):
            per_position[pos].append(value)
        complete = all(v is not None for v in values)
        if complete:
            tasks.append(average(values))
        if domain in ("shopping", "travel"):
            chain_success = 0 if 0 in values else (1 if complete else None)
        else:
            chain_success = values[-1]
        if complete and fully_scored_metric is not None:
            dataset = {
                "shopping": "webshop",
                "travel": "travelplan",
                "search": "websearch",
                "math": "math",
                "physics": "phys",
            }[domain]
            chain_success = int(fully_scored_metric(dataset, values))
        successes.append(chain_success)
        if result.get("slot_progress") is not None:
            slots.append(result["slot_progress"])
        if "rewards" in result:
            rewards.extend(v for v in result["rewards"].values() if v is not None)
        if "search_calls" in result:
            searches.append(result["search_calls"])
        if "actor_tokens" in result:
            tokens.append(result["actor_tokens"])
            judges.append(result["judge_tokens"])
        if result.get("scorer"):
            scorers.add(str(result["scorer"]))
    ns, nc = len(all_scores), len(successes)
    scored = [v for v in all_scores if v is not None]
    resolved = [v for v in successes if v is not None]
    micro = average(scored) if len(scored) == ns else None
    ps = micro
    aggregation = "micro_subtasks"
    if domain == "shopping":
        ps = (
            average([mean(v) for v in per_position.values()])
            if len(scored) == ns
            else None
        )
        aggregation = "macro_step_position"
    if domain in ("math", "physics"):
        ps = average(tasks) if len(scored) == ns else None
        aggregation = "macro_chain"
    rate = average(resolved) if len(resolved) == nc else None
    out = dict(
        expected_chains=nc,
        expected_subtasks=ns,
        resolved_chains=len(resolved),
        scored_subtasks=len(scored),
        passed_subtasks=sum(scored),
        successful_chains=sum(resolved),
        SR=rate,
        PS=ps,
        PS_aggregation=aggregation,
        scorer=sorted(scorers),
        SR_bounds=[sum(resolved) / nc, (sum(resolved) + nc - len(resolved)) / nc],
        micro_PS_bounds=[sum(scored) / ns, (sum(scored) + ns - len(scored)) / ns],
        mean_actor_tokens_per_chain=average(tokens) if len(tokens) == nc else None,
        mean_local_judge_tokens_per_chain=average(judges)
        if len(judges) == nc
        else None,
    )
    if aggregation != "micro_subtasks":
        out["micro_PS"] = micro
    if domain == "travel":
        out.update(
            sPS=average(slots) if len(scored) == ns else None,
            groups_with_scored_constraints=len(slots),
        )
    if domain == "shopping":
        out["mean_attribute_reward"] = average(rewards) if len(rewards) == ns else None
    if domain == "search":
        out.update(
            final_Acc=rate,
            mean_search_calls=average(searches) if len(searches) == nc else None,
        )
    return out
