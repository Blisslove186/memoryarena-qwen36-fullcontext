"""Compare two Search scorers on the same saved actor submissions, without inference."""

from collections import Counter
from contextlib import contextmanager
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from .traces import atomic


FIELDS = [
    "chain_id",
    "subtask_id",
    "is_final",
    "primary_label",
    "secondary_label",
    "manual_verdict",
    "manual_notes",
    "question",
    "answer",
    "primary_reference",
    "secondary_reference",
    "actor_attempt",
    "actor_trace",
    "submission_file",
    "primary_score_file",
    "primary_score_trace",
    "secondary_score_file",
    "secondary_score_trace",
]


def _load(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def _status(primary, secondary):
    if primary is None and secondary is None:
        return "both_missing"
    if primary is None:
        return "primary_missing"
    if secondary is None:
        return "secondary_missing"
    return "agreement" if primary == secondary else "disagreement"


def _counts(records):
    counts = Counter(row["status"] for row in records)
    joint = counts["agreement"] + counts["disagreement"]
    return {
        "expected": len(records),
        "both_scored": joint,
        **{
            k: counts[k]
            for k in (
                "agreement",
                "disagreement",
                "primary_missing",
                "secondary_missing",
                "both_missing",
            )
        },
        "primary_1_secondary_0": sum(
            r["primary_label"] == 1 and r["secondary_label"] == 0 for r in records
        ),
        "primary_0_secondary_1": sum(
            r["primary_label"] == 0 and r["secondary_label"] == 1 for r in records
        ),
        "agreement_over_both_scored": counts["agreement"] / joint if joint else None,
    }


def _range(values):
    if not values:
        return {"score": None, "bounds": [None, None]}
    missing = values.count(None)
    passed = sum(v for v in values if v is not None)
    lower = passed / len(values)
    return {
        "score": None if missing else lower,
        "bounds": [lower, (passed + missing) / len(values)],
    }


def _metrics(chains, rows, side):
    key = side + "_label"
    sr = _range([row[key] for row in chains])
    micro = _range([row[key] for row in rows])
    per_chain = [c[side + "_PS"] for c in chains]
    macro = (
        None
        if not chains or any(p["score"] is None for p in per_chain)
        else mean(p["score"] for p in per_chain)
    )
    return {
        "SR": sr["score"],
        "SR_bounds": sr["bounds"],
        "PS_macro_chain": macro,
        "PS_macro_chain_bounds": [
            mean(p["bounds"][i] for p in per_chain) if chains else None for i in (0, 1)
        ],
        "PS_micro_subtask": micro["score"],
        "PS_micro_subtask_bounds": micro["bounds"],
        "scored_final_subtasks": sum(row[key] is not None for row in chains),
        "scored_subtasks": sum(row[key] is not None for row in rows),
    }


def _review_key(row):
    return (row["chain_id"], row["subtask_id"], row["actor_attempt"])


def _spreadsheet_value(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


@contextmanager
def _review_field_limit(path):
    # A single complete answer can exceed csv's default 128 KiB field limit.
    # csv.field_size_limit is process-wide; the stage report runs under the run lock.
    previous = csv.field_size_limit()
    csv.field_size_limit(max(previous, min(path.stat().st_size, 1 << 30)))
    try:
        yield
    finally:
        csv.field_size_limit(previous)


def _reviews(json_path, tsv_path):
    existing = _load(json_path) or {}
    saved = {_review_key(r): r for r in existing.get("manual_reviews", [])}
    if tsv_path.is_file():
        with (
            _review_field_limit(tsv_path),
            tsv_path.open(encoding="utf-8-sig", newline="") as stream,
        ):
            reader = csv.DictReader(stream, delimiter="\t")
            if not {
                "chain_id",
                "subtask_id",
                "actor_attempt",
                "manual_verdict",
                "manual_notes",
            }.issubset(reader.fieldnames or []):
                raise ValueError(f"Unrecognized manual-review columns in {tsv_path}")
            for row in reader:
                key = _review_key(row)
                if row["manual_verdict"] or row["manual_notes"]:
                    previous = saved.get(key, {})
                    for field in ("manual_verdict", "manual_notes"):
                        if field in previous and row[field] == _spreadsheet_value(
                            previous[field]
                        ):
                            row[field] = previous[field]
                    saved[key] = {
                        k: row[k]
                        for k in (
                            "chain_id",
                            "subtask_id",
                            "actor_attempt",
                            "manual_verdict",
                            "manual_notes",
                        )
                    }
                else:
                    saved.pop(key, None)
    return saved


def _write_tsv(path, rows):
    with NamedTemporaryFile(
        "w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False
    ) as stream:
        part = Path(stream.name)
        try:
            writer = csv.DictWriter(
                stream,
                FIELDS,
                delimiter="\t",
                extrasaction="ignore",
                lineterminator="\n",
            )
            writer.writeheader()
            for row in rows:
                # Spreadsheet applications can evaluate even quoted TSV fields.
                # The JSON sibling retains exact source text for analysis.
                writer.writerow(
                    {key: _spreadsheet_value(value) for key, value in row.items()}
                )
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            stream.close()
            part.unlink(missing_ok=True)
            raise
    try:
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def write_comparison(
    stage_dir, expected, primary_file, secondary_file, *, metadata=None,
    scorers=("qwen", "mage-match"),
):
    """Compare two score JSONs on the same submissions for frozen Search IDs.

    Filenames are basenames including .json. Optional metadata maps chain ID ->
    subtask ID -> question, primary_reference, secondary_reference. All artifact
    pointers are relative to stage_dir. Missing scores remain null.
    """
    stage_dir = Path(stage_dir)
    if primary_file == secondary_file or any(
        Path(f).name != f for f in (primary_file, secondary_file)
    ):
        raise ValueError("Expected distinct score basenames")
    json_path = stage_dir / "search-comparison.json"
    tsv_path = stage_dir / "search-disagreements.tsv"
    reviews = _reviews(json_path, tsv_path)
    rows, chains = [], []
    for tid, ids in expected.items():
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid frozen subtask sequence for Search/{tid}")
        base = Path("search") / tid
        actor_path = stage_dir / base / "submissions.json"
        actor_bytes = actor_path.read_bytes() if actor_path.is_file() else None
        saved = json.loads(actor_bytes) if actor_bytes is not None else None
        digest = (
            hashlib.sha256(actor_bytes).hexdigest() if actor_bytes is not None else None
        )
        results = [_load(stage_dir / base / f) for f in (primary_file, secondary_file)]
        actor = saved["actor_attempt"] if saved else None
        if saved and (
            not actor
            or saved["chain_id"] != tid
            or saved["expected"] != ids
            or set(saved["submissions"]) != set(ids)
        ):
            raise ValueError(
                f"Saved actor submissions disagree with manifest in {base}"
            )
        for result, name in zip(results, scorers):
            if result is None:
                continue
            if (
                not saved
                or result["chain_id"] != tid
                or result["actor_attempt"] != actor
            ):
                raise ValueError(
                    f"{name} scores do not identify the same actor attempt in {base}"
                )
            if (
                "submissions_sha256" in result
                and result["submissions_sha256"] != digest
            ):
                raise ValueError(
                    f"{name} actor submissions checksum mismatch in {base}"
                )
            if result.get("scorer") != name:
                raise ValueError(
                    f"Expected {name} scorer in {base}, found {result.get('scorer')!r}"
                )
            if not set(result["outcomes"]).issubset(ids):
                raise ValueError(f"Unexpected scored subtask in {base}")
        part = []
        for sid in ids:
            item = saved["submissions"][sid] if saved else None
            meta = (metadata or {}).get(tid, {}).get(sid, {})
            row = {
                "chain_id": tid,
                "subtask_id": sid,
                "is_final": sid == ids[-1],
                "question": meta.get("question"),
                "answer": item["answer"] if item is not None else None,
                "primary_reference": meta.get("primary_reference"),
                "secondary_reference": meta.get("secondary_reference"),
                "actor_attempt": actor,
                "actor_trace": (base / actor / "trace.jsonl.gz").as_posix()
                if actor
                else None,
                "submission_file": (base / "submissions.json").as_posix()
                if saved
                else None,
                "window_forced_zero": sid in (saved or {}).get("window_zero", []),
            }
            for prefix, filename, result in zip(
                ("primary", "secondary"), (primary_file, secondary_file), results
            ):
                label = result["outcomes"].get(sid) if result else None
                if label is not None and (
                    type(label) is not int or label not in (0, 1)
                ):
                    raise ValueError(
                        f"Unexpected {prefix} label for {base}/{sid}: {label!r}"
                    )
                attempt = (
                    (
                        result.get("verdict_attempts", {}).get(sid)
                        or result.get("score_attempt")
                    )
                    if result
                    else None
                )
                row[prefix + "_label"] = label
                row[prefix + "_score_file"] = (
                    (base / filename).as_posix() if result else None
                )
                row[prefix + "_score_trace"] = (
                    (base / attempt / "trace.jsonl.gz").as_posix() if attempt else None
                )
            row["status"] = _status(row["primary_label"], row["secondary_label"])
            review = reviews.get(_review_key(row), {})
            row.update(
                manual_verdict=review.get("manual_verdict", ""),
                manual_notes=review.get("manual_notes", ""),
            )
            part.append(row)
        rows.extend(part)
        final = part[-1]
        chains.append(
            {
                "chain_id": tid,
                "final_subtask_id": ids[-1],
                "actor_attempt": actor,
                "submissions_sha256": digest,
                "primary_label": final["primary_label"],
                "secondary_label": final["secondary_label"],
                "status": final["status"],
                "subtask_counts": _counts(part),
                **{
                    side + "_PS": _range([r[side + "_label"] for r in part])
                    for side in ("primary", "secondary")
                },
            }
        )
    summary = {
        "primary": scorers[0],
        "secondary": scorers[1],
        "primary_file": primary_file,
        "secondary_file": secondary_file,
        "subtasks": _counts(rows),
        "chain_finals": _counts(chains),
        **{
            side + "_metrics": _metrics(chains, rows, side)
            for side in ("primary", "secondary")
        },
    }
    atomic(
        json_path,
        {
            "summary": summary,
            "chains": chains,
            "subtasks": rows,
            "manual_reviews": list(reviews.values()),
        },
    )
    _write_tsv(tsv_path, (r for r in rows if r["status"] == "disagreement"))
    return summary
