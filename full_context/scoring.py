"""Report immutable denominators and separate unresolved infrastructure cases."""

from statistics import mean


def average(seq):
    return mean(seq) if seq else None


def summarize(domain, expected, results, fully_scored_metric=None):
    successes, tasks, all_scores = [], [], []
    slots, rewards, searches, tokens, judges, scorers = [], [], [], [], [], set()
    for chain_id, ids in expected.items():
        result = results.get(chain_id, {})
        values = [result.get("outcomes", {}).get(i) for i in ids]
        all_scores.extend(values)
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
    rate = average(resolved) if len(resolved) == nc else None
    out = dict(
        expected_chains=nc,
        expected_subtasks=ns,
        resolved_chains=len(resolved),
        scored_subtasks=len(scored),
        passed_subtasks=sum(scored),
        successful_chains=sum(resolved),
        SR=rate,
        PS=micro,
        PS_aggregation="micro_subtasks",
        scorer=sorted(scorers),
        SR_bounds=[sum(resolved) / nc, (sum(resolved) + nc - len(resolved)) / nc],
        micro_PS_bounds=[sum(scored) / ns, (sum(scored) + ns - len(scored)) / ns],
        mean_actor_tokens_per_chain=average(tokens) if len(tokens) == nc else None,
        mean_local_judge_tokens_per_chain=average(judges)
        if len(judges) == nc
        else None,
    )
    if domain in ("math", "physics"):
        out["macro_PS"] = average(tasks) if len(scored) == ns else None
        out["mage_keyword_scores"] = alternative_metrics(
            expected, results, "mage_outcomes", whole_chain=False,
        )
    if domain == "travel":
        out.update(
            sPS=average(slots) if len(scored) == ns else None,
            groups_with_scored_constraints=len(slots),
            memoryarena_legacy_scores=alternative_metrics(
                expected, results, "legacy_outcomes", whole_chain=True,
            ),
        )
    if domain == "shopping":
        out["mean_environment_reward"] = (
            average(rewards) if len(rewards) == ns else None
        )
    if domain == "search":
        out.update(
            final_Acc=rate,
            mean_search_calls=average(searches) if len(searches) == nc else None,
        )
    return out


def alternative_metrics(expected, results, field, *, whole_chain):
    chains, subtasks = [], []
    for chain_id, ids in expected.items():
        outcomes = results.get(chain_id, {}).get(field, {})
        values = [outcomes.get(i) for i in ids]
        subtasks.extend(values)
        success = (0 if 0 in values else 1 if None not in values else None)
        chains.append(success if whole_chain else values[-1])
    return {
        "SR": average(chains) if None not in chains else None,
        "PS": average(subtasks) if None not in subtasks else None,
        "scored_subtasks": sum(score is not None for score in subtasks),
        "expected_subtasks": len(subtasks),
    }
