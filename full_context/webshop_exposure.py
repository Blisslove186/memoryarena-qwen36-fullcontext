"""Audit the native WebShop terminal verdict along the actual actor input path."""

import gzip
import hashlib
import json
from pathlib import Path
import zlib

from .actor_client import ProtocolError, assert_mage_webshop_prompt
from .traces import atomic


VERDICTS = {
    "CURRENT WEB PAGE: {Result: [Success]}": "Success",
    "CURRENT WEB PAGE: {Result: [False]}": "False",
}
TRACE_ERRORS = (
    OSError,
    EOFError,
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    ProtocolError,
    zlib.error,
)


def _rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            yield number, json.loads(line)


def _counts(sources, requests):
    same, cross = set(), set()
    requested = set()
    seen_requests = 0
    for request in requests:
        requested.update(request["same_subtask_sources"])
        requested.update(request["earlier_subtask_sources"])
        if request["status"] == "confirmed":
            seen_requests += 1
            same.update(request["same_subtask_sources"])
            cross.update(request["earlier_subtask_sources"])
    seen = same | cross
    return {
        "generated": len(sources),
        "generated_success": sum(s["verdict"] == "Success" for s in sources),
        "generated_false": sum(s["verdict"] == "False" for s in sources),
        "sources_confirmed": len(seen),
        "sources_confirmed_success": sum(
            s["verdict"] == "Success" and s["id"] in seen for s in sources
        ),
        "sources_confirmed_false": sum(
            s["verdict"] == "False" and s["id"] in seen for s in sources
        ),
        "sources_confirmed_same_subtask": len(same),
        "sources_confirmed_cross_subtask": len(cross),
        "sources_without_confirmed_exposure": len(sources) - len(seen),
        "sources_never_in_later_request": len(sources) - len(requested),
        "sources_only_in_unconfirmed_requests": len(requested - seen),
        "confirmed_requests_with_verdict": seen_requests,
        "unconfirmed_requests_with_verdict": len(requests) - seen_requests,
    }


def _audit_attempt(directory, expected):
    sources, requests, errors = [], [], []
    completed, previous_traces, previous_sources = [], [], []
    current_actions, current_sources = [], []
    decisions = set()
    active = bought_session = pending = outstanding_turn = None
    reached_actor = False
    failure_reason = None
    # The decision event is written only after the client verifies the actual
    # response's prompt IDs against the tokenization of the submitted request.
    evidence = directory / "step-evidence.jsonl.gz"
    if evidence.is_file():
        try:
            for _, row in _rows(evidence):
                if row["kind"] == "decision":
                    decisions.add((row["active_subtask"], row["step"]))
        except TRACE_ERRORS as exc:
            errors.append(f"step-evidence: {exc}")

    trace = directory / "trace.jsonl.gz"
    try:
        for line, row in _rows(trace):
            kind = row["kind"]
            sid, step = row.get("active_subtask"), row.get("step")
            if kind == "chain_start":
                reached_actor = True
                if str(row["chain_id"]) != directory.parent.name:
                    raise ValueError("chain_start belongs to a different chain")
            elif kind == "begin":
                reached_actor = True
                if active is not None or sid in completed:
                    raise ValueError("invalid subtask transition")
                active, bought_session = sid, None
                current_actions, current_sources = [], []
            elif kind == "actor_request":
                if (
                    outstanding_turn is not None
                    or active is None
                    or sid != active
                    or step != len(current_actions) + 1
                ):
                    raise ValueError("request does not follow the recorded actions")
                outstanding_turn = (sid, step)
                history = row["mage_webshop_history"]
                if history["previous_traces"] != previous_traces or history[
                    "current_action_chain"
                ] != "".join(current_actions):
                    raise ValueError(
                        "recorded actor history differs from native actions"
                    )
                assert_mage_webshop_prompt(
                    row["payload"]["messages"],
                    previous_traces,
                    history["current_action_chain"],
                )
                pending = None
                if current_sources or previous_sources:
                    pending = {
                        "subtask": sid,
                        "step": step,
                        "request_line": line,
                        "input_tokens": row["input_tokens"],
                        "transport_retries": 0,
                        "same_subtask_sources": current_sources.copy(),
                        "earlier_subtask_sources": previous_sources.copy(),
                        "status": "no_verified_response",
                    }
                    requests.append(pending)
            elif (
                kind
                in {"actor_response", "actor_transport_retry", "actor_window_rejected"}
                and pending
            ):
                if (sid, step) != (pending["subtask"], pending["step"]):
                    raise ValueError(
                        "response or transport event belongs to a different request"
                    )
                if kind == "actor_transport_retry":
                    pending["transport_retries"] += 1
                elif kind == "actor_window_rejected":
                    pending["status"] = "window_rejected"
                else:
                    response = row["response"]
                    count = pending["input_tokens"]
                    valid = (
                        count == response.get("usage", {}).get("prompt_tokens")
                        and count == len(response.get("prompt_token_ids") or [])
                        and bool(response.get("choices"))
                        and isinstance(response["choices"][0].get("message"), dict)
                    )
                    pending["response_line"] = line
                    pending["status"] = (
                        "confirmed"
                        if valid and (sid, step) in decisions
                        else "response_without_verified_decision"
                        if valid
                        else "invalid_response"
                    )
            elif kind == "shopping_step":
                if outstanding_turn != (sid, step):
                    raise ValueError("shopping_step has no matching actor request")
                outstanding_turn = None
                action, params, obs = (
                    row["action"],
                    row["parameters"],
                    row["observation"],
                )
                current_actions.append(
                    f"Action:{action}[{json.dumps(params)}]\nObservation: {obs}\n"
                )
                # Completion of the action is also evidence of a consumed and
                # checked response when a legacy run has no decision sidecar.
                if (
                    pending
                    and pending["status"] == "response_without_verified_decision"
                ):
                    pending["status"] = "confirmed"
                pending = None
                if action != "click" or row["valid"] is not True:
                    continue
                if params == {"button": "Buy Now"} and obs == "shopping is finished.":
                    bought_session = row["session"]
                if obs in VERDICTS:
                    if bought_session is None or row["session"] != bought_session:
                        raise ValueError(
                            "terminal verdict without an observed purchase in this session"
                        )
                    source_id = f"{sid}:{step}"
                    sources.append(
                        {
                            "id": source_id,
                            "subtask": sid,
                            "step": step,
                            "session": bought_session,
                            "trace_line": line,
                            "verdict": VERDICTS[obs],
                        }
                    )
                    current_sources.append(source_id)
            elif kind == "end":
                fragment = row["mage_shopping_trace"]
                if (
                    outstanding_turn is not None
                    or sid != active
                    or not fragment.endswith("\n" + "".join(current_actions))
                ):
                    raise ValueError(
                        "saved subtask fragment differs from its native action chain"
                    )
                previous_traces.append(fragment)
                previous_sources.extend(current_sources)
                completed.append(sid)
                active = pending = None
            elif kind == "attempt_failure":
                failure_reason = row["reason"]
            elif kind == "infrastructure_error":
                failure_reason = "legacy_infrastructure_error"
    except TRACE_ERRORS as exc:
        errors.append(f"trace: {exc}")
    if expected is not None and completed != expected:
        errors.append(
            "selected actor trace does not cover its submitted subtask sequence"
        )
    return {
        "actor_started": reached_actor,
        "failure_reason": failure_reason,
        "infrastructure_error": failure_reason
        in {"confirmed_infrastructure_error", "legacy_infrastructure_error"},
        "completed_subtasks": completed,
        "audit_status": "partial" if errors else "ok",
        "errors": errors,
        "counts": _counts(sources, requests),
        "sources": sources,
        "requests": requests,
    }


def audit_chain(chain_dir):
    """Read each attempt independently; use the persisted actor as the primary unit."""
    folder = Path(chain_dir)
    selected = expected = None
    scored, errors = False, []
    scoring_attempts = set()
    try:
        if (folder / "submissions.json").is_file():
            saved_bytes = (folder / "submissions.json").read_bytes()
            saved = json.loads(saved_bytes)
            if str(saved["chain_id"]) != folder.name:
                raise ValueError("submissions belong to a different chain")
            if (
                not isinstance(saved["actor_attempt"], str)
                or not isinstance(saved["expected"], list)
                or not saved["expected"]
            ):
                raise ValueError("invalid actor attempt or subtask sequence")
            selected, expected = saved["actor_attempt"], saved["expected"]
            if list(saved["submissions"]) != expected:
                raise ValueError(
                    "saved submissions differ from the expected subtask sequence"
                )
        if (folder / "result.json").is_file():
            result = json.loads((folder / "result.json").read_bytes())
            if not selected or result["actor_attempt"] != selected:
                raise ValueError("result does not identify the persisted actor attempt")
            if (
                result.get("submissions_sha256")
                and result["submissions_sha256"]
                != hashlib.sha256(saved_bytes).hexdigest()
            ):
                raise ValueError("result references a different submissions digest")
            scoring_attempts = set(result.get("verdict_attempts", {}).values())
            scored = all(
                result.get("outcomes", {}).get(sid) in (0, 1) for sid in expected
            )
    except TRACE_ERRORS as exc:
        errors.append(str(exc))
    attempts = {
        path.name: _audit_attempt(path, expected if path.name == selected else None)
        for path in sorted(folder.glob("attempt-*"))
        if path.is_dir()
    }
    if selected and selected not in attempts:
        errors.append("selected actor attempt directory is missing")
    for name, attempt in attempts.items():
        if name == selected:
            attempt["role"] = "accepted_actor"
        elif attempt["actor_started"]:
            attempt["role"] = "other_actor"
        elif name in scoring_attempts:
            attempt["role"] = "scoring_only"
            if not (folder / name / "trace.jsonl.gz").is_file():
                attempt.update(audit_status="not_applicable", errors=[])
        else:
            attempt["role"] = "no_actor_evidence"
    primary = attempts.get(selected, {})
    return {
        "chain_id": folder.name,
        "actor_attempt": selected,
        "scored": scored,
        "accepted_audited": bool(
            primary.get("actor_started")
            and primary.get("audit_status") == "ok"
            and not errors
        ),
        "errors": errors,
        "attempts": attempts,
    }


def write_stage_report(base, ids):
    """Write per-chain evidence and a coverage-aware summary beside the domain results."""
    base = Path(base)
    ids = list(map(str, ids))
    totals = _counts([], [])
    counts = dict.fromkeys(
        (
            "accepted_chains",
            "scored_chains",
            "accepted_audited_chains",
            "chains_with_generated_verdict",
            "chains_with_same_subtask_exposure",
            "chains_with_cross_subtask_exposure",
            "other_actor_attempts",
            "other_actor_attempts_with_failure",
            "other_actor_attempts_with_infrastructure_error",
            "other_actor_attempts_with_partial_audit",
        ),
        0,
    )
    other_totals = totals.copy()
    index = {}
    for sid in ids:
        folder = base / sid
        report = audit_chain(folder)
        selected = report["actor_attempt"]
        counts["accepted_chains"] += selected is not None
        counts["scored_chains"] += report["scored"]
        path = None
        if folder.is_dir():
            path = f"{sid}/webshop-exposure.json"
            atomic(base / path, report)
        index[sid] = {
            "report": path,
            "actor_attempt": selected,
            "scored": report["scored"],
            "accepted_audited": report["accepted_audited"],
        }
        for name, attempt in report["attempts"].items():
            if name != selected and attempt["actor_started"]:
                counts["other_actor_attempts"] += 1
                counts["other_actor_attempts_with_failure"] += (
                    attempt["failure_reason"] is not None
                )
                counts["other_actor_attempts_with_infrastructure_error"] += attempt[
                    "infrastructure_error"
                ]
                counts["other_actor_attempts_with_partial_audit"] += (
                    attempt["audit_status"] != "ok"
                )
                for key, value in attempt["counts"].items():
                    other_totals[key] += value
        if not report["accepted_audited"]:
            continue
        counts["accepted_audited_chains"] += 1
        fields = report["attempts"][selected]["counts"]
        for key, value in fields.items():
            totals[key] += value
        counts["chains_with_generated_verdict"] += fields["generated"] > 0
        counts["chains_with_same_subtask_exposure"] += (
            fields["sources_confirmed_same_subtask"] > 0
        )
        counts["chains_with_cross_subtask_exposure"] += (
            fields["sources_confirmed_cross_subtask"] > 0
        )
    result = {
        "schema": 1,
        "expected_chains": len(ids),
        **counts,
        "accepted_audited_counts": totals,
        "other_actor_attempts_observed_counts": other_totals,
        "chains": index,
    }
    atomic(base / "webshop-exposure.json", result)
    return result
