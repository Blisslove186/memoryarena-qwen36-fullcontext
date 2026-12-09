import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from full_context.search_comparison import write_comparison


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name)
        self.expected = {"11": ["0", "1"], "20": ["0"]}
        self.primary = "result.json"
        self.secondary = "score-mage-match.json"
        self.meta = {
            "11": {
                "0": {
                    "question": "What?",
                    "primary_reference": "R1",
                    "secondary_reference": "R2",
                }
            }
        }

    def save(self, path, value):
        path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")

    def chain(self, tid, qwen, mage, answer="=1+2\nAnswer"):
        ids = self.expected[tid]
        directory = self.stage / "search" / tid
        directory.mkdir(parents=True, exist_ok=True)
        actor = {
            "chain_id": tid,
            "expected": ids,
            "actor_attempt": "attempt-actor",
            "submissions": {sid: {"answer": answer, "tool_counts": {}} for sid in ids},
            "window_zero": [],
        }
        self.save(directory / "submissions.json", actor)
        digest = hashlib.sha256(
            (directory / "submissions.json").read_bytes()
        ).hexdigest()
        for name, mode, scores in [
            (self.primary, "qwen", qwen),
            (self.secondary, "mage-match", mage),
        ]:
            if scores is None:
                continue
            self.save(
                directory / name,
                {
                    "chain_id": tid,
                    "scorer": mode,
                    "actor_attempt": actor["actor_attempt"],
                    "submissions_sha256": digest,
                    "outcomes": dict(zip(ids, scores, strict=True)),
                    "score_attempt": "attempt-2",
                    "verdict_attempts": {
                        sid: "attempt-1"
                        for sid, score in zip(ids, scores)
                        if score is not None
                    },
                },
            )

    def run_report(self):
        return write_comparison(
            self.stage, self.expected, self.primary, self.secondary, metadata=self.meta
        )

    def test_partial_denominators_and_matching(self):
        self.chain("11", [1, None], [0, 1])
        summary = self.run_report()
        self.assertEqual(summary["subtasks"]["expected"], 3)
        for key in ("disagreement", "primary_missing", "both_missing", "both_scored"):
            self.assertEqual(summary["subtasks"][key], 1, key)
        self.assertEqual(summary["chain_finals"]["disagreement"], 0)
        self.assertIsNone(summary["primary_metrics"]["SR"])
        self.assertEqual(summary["primary_metrics"]["PS_macro_chain_bounds"], [0.25, 1])
        self.assertEqual(
            summary["secondary_metrics"]["PS_macro_chain_bounds"], [0.25, 0.75]
        )
        data = json.loads((self.stage / "search-comparison.json").read_bytes())
        self.assertEqual(
            data["subtasks"][0]["primary_score_trace"],
            "search/11/attempt-1/trace.jsonl.gz",
        )
        self.assertEqual(data["subtasks"][0]["answer"], "=1+2\nAnswer")
        self.assertEqual(
            data["subtasks"][1]["primary_score_trace"],
            "search/11/attempt-2/trace.jsonl.gz",
        )
        self.assertIsNone(data["subtasks"][2]["answer"])
        self.assertIsNone(data["subtasks"][2]["actor_attempt"])

    def test_complete_results_and_roundtrip_manual_notes(self):
        self.chain("11", [1, 0], [0, 0])
        self.chain("20", [1], [1])
        summary = self.run_report()
        self.assertEqual(summary["primary_metrics"]["PS_macro_chain"], 0.75)
        self.assertAlmostEqual(summary["primary_metrics"]["PS_micro_subtask"], 2 / 3)
        self.assertEqual(summary["secondary_metrics"]["SR"], 0.5)
        self.assertEqual(summary["subtasks"]["agreement"], 2)
        path = self.stage / "search-disagreements.tsv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            fields, rows = reader.fieldnames, list(reader)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["answer"], "'=1+2\nAnswer")
        self.assertEqual(rows[0]["secondary_reference"], "R2")
        rows[0].update(manual_verdict="1", manual_notes="- 人工核实\t证据\n原文")
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
        self.run_report()
        with path.open(encoding="utf-8-sig", newline="") as f:
            checked = list(csv.DictReader(f, delimiter="\t"))
        self.assertEqual(checked[0]["manual_notes"], "'" + rows[0]["manual_notes"])
        # If a score disappears temporarily, preserve notes without presenting
        # that unscored task as a disagreement; restore notes when it reappears.
        (self.stage / "search/11" / self.secondary).unlink()
        self.run_report()
        self.chain("11", [1, 0], [0, 0])
        self.run_report()
        data = json.loads((self.stage / "search-comparison.json").read_bytes())
        self.assertEqual(data["subtasks"][0]["manual_notes"], rows[0]["manual_notes"])

    def test_roundtrip_long_model_output_restores_field_limit(self):
        long_answer = "x" * 140_000 + "\n原文"
        self.chain("11", [1, 0], [0, 0], answer=long_answer)
        previous = csv.field_size_limit(131072)
        try:
            self.run_report()
            self.run_report()
            self.assertEqual(csv.field_size_limit(), 131072)
        finally:
            csv.field_size_limit(previous)
        data = json.loads((self.stage / "search-comparison.json").read_bytes())
        self.assertEqual(data["subtasks"][0]["answer"], long_answer)

    def test_refuse_crossed_attempts_and_wrong_checksum(self):
        self.chain("11", [1, 0], [0, 0])
        target = self.stage / "search/11" / self.secondary
        value = json.loads(target.read_bytes())
        self.save(target, {**value, "actor_attempt": "wrong"})
        with self.assertRaisesRegex(ValueError, "same actor attempt"):
            self.run_report()
        self.save(target, {**value, "submissions_sha256": "stale"})
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_report()
        del value["submissions_sha256"]
        self.save(target, value)
        self.assertEqual(self.run_report()["subtasks"]["disagreement"], 1)
