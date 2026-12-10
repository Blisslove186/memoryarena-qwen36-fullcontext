import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from full_context.adapters import search_mage as search


class SearchScoreTests(unittest.TestCase):
    def test_primary_needs_only_bundle_answers_and_keeps_missing_scores(self):
        ctx = SimpleNamespace(event=Mock(), forced_zero={"2"})
        row = {"answers": ["A", "B", "C", "D"]}
        submissions = {
            "0": {"answer": "A", "cited_docids": [], "tool_counts": {"search": 2}},
            "3": {"answer": "", "cited_docids": ["22"], "tool_counts": {"search": 1}},
        }
        matcher = SimpleNamespace(
            extract_exact_answer=str.strip, answer_matches=str.__eq__
        )
        with (
            patch.object(search, "load_rows", return_value={"42": row}),
            patch.object(search.legacy, "matcher", return_value=matcher),
            patch.object(search.legacy, "references", side_effect=AssertionError),
        ):
            result = search.score(ctx, "42", submissions)
        self.assertEqual(result["outcomes"], {"0": 1, "1": None, "2": 0, "3": 0})
        self.assertEqual(result["search_calls"], 1)
        self.assertEqual(result["all_subtask_search_calls"], 3)
        self.assertEqual(result["scorer"], "mage-match")

    def test_qwen_secondary_and_side_by_side_references(self):
        with patch.object(
            search.legacy, "score", return_value={"scorer": "qwen"}
        ) as qwen:
            self.assertEqual(
                search.score(None, "0", {}, mode="qwen")["backend"], "mage-hybrid"
            )
            qwen.assert_called_once_with(None, "0", {}, mode="qwen")
        with patch.object(
            search.legacy,
            "comparison_metadata",
            return_value={
                "0": {
                    "1": {
                        "question": "number?",
                        "primary_reference": "2078",
                        "secondary_reference": "2,078",
                    }
                }
            },
        ):
            row = search.comparison_metadata(["0"])["0"]["1"]
        self.assertEqual(row["primary_reference"], "2,078")
        self.assertEqual(row["secondary_reference"], "2078")

    def test_window_keeps_actual_searches_before_skipped_final_submission(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            with gzip.open(directory / "trace.jsonl.gz", "wt", encoding="utf8") as out:
                for sub, tool in (
                    ("0", "search"),
                    ("1", "search"),
                    ("1", "get_document"),
                ):
                    out.write(
                        json.dumps(
                            {
                                "kind": "search_tool_observation",
                                "subtask": sub,
                                "tool": tool,
                            }
                        )
                        + "\n"
                    )
            ctx = SimpleNamespace(
                event=Mock(), source_directory=directory, forced_zero={"1"}
            )
            row = {"answers": ["A", "B"]}
            matcher = SimpleNamespace(
                extract_exact_answer=str.strip, answer_matches=str.__eq__
            )
            with (
                patch.object(search, "load_rows", return_value={"0": row}),
                patch.object(search.legacy, "matcher", return_value=matcher),
            ):
                result = search.score(
                    ctx,
                    "0",
                    {"0": {"answer": "A", "tool_counts": {"search": 1}}, "1": None},
                )
            self.assertEqual(result["outcomes"], {"0": 1, "1": 0})
            self.assertEqual(
                (result["all_subtask_search_calls"], result["search_calls"]), (2, 1)
            )


@unittest.skipUnless(
    os.getenv("MAGE_ROOT")
    and Path(os.environ["MAGE_ROOT"], "benchmark/websearch/search_env.py").is_file(),
    "requires pinned MAGE checkout and Search worker dependencies",
)
class NativeSearchTests(unittest.TestCase):
    def test_react_visibility_citations_and_submissions(self):
        try:
            search.load_mage_module("websearch", "search_mage_agent")
        except ModuleNotFoundError as error:
            if error.name in {"faiss", "openai", "pydantic", "numpy"}:
                self.skipTest(f"Search worker dependency missing: {error.name}")
            raise
        events, ends, requests = [], {}, []
        script = iter(
            [
                'search[{"query":"submitted keywords"}]',
                'get_document[{"docid":"14"}]',
                'Finish[{"response":"answer: first choice; docids: [14]"}]',
                'Finish[{"response":"answer: different choice; docids: [14, 77, 914, bogus]"}]',
                'Finish[{"response":"answer: final choice; docids: [14]"}]',
            ]
        )
        ctx = SimpleNamespace(active=None, last_finish_reason="stop")
        ctx.begin = lambda sub: setattr(ctx, "active", sub)
        ctx.end = lambda sub, answer, **kw: ends.update({sub: (answer, kw)})
        ctx.event = lambda kind, **kw: events.append((kind, kw))

        def ask(prompt, history, chain, *, thinking):
            requests.append((ctx.active, prompt, history, chain, thinking))
            return next(script)

        ctx.ask_react = ask

        def get_document(docid):
            if docid == "914":
                return json.dumps({"error": "unknown document"})
            return json.dumps({"docid": docid, "text": "actual read"})

        env = SimpleNamespace(
            search_top_k=10,
            snippet_max_chars=512,
            search=lambda query: json.dumps(
                [
                    {"docid": "14", "snippet": "evidence stub"},
                    {"docid": "77", "snippet": "another stub"},
                ]
            ),
            get_document=get_document,
        )
        row = {
            "questions": ["current clue", "unseen later clue", "global objective"],
            "answers": ["HIDDEN-A", "HIDDEN-B", "HIDDEN-C"],
        }
        with (
            patch.object(search, "environment", return_value=env),
            patch.object(search, "load_rows", return_value={"42": row}),
        ):
            search.run(ctx, "42")
        self.assertTrue(all(not request[-1] for request in requests))
        first_prompt = requests[0][1]
        self.assertIn("global objective", first_prompt)
        self.assertNotIn("unseen later clue", first_prompt)
        self.assertNotIn("Store this", first_prompt)
        self.assertFalse(any("HIDDEN-" in request[1] for request in requests))
        self.assertEqual(ends["0"][0]["answer"], "first choice")
        self.assertIn(ends["0"][1]["mage_react_trace"], requests[3][2])
        self.assertIn("actual read", requests[3][2])
        self.assertTrue(ends["0"][1]["mage_react_trace"].startswith("current clue\n"))
        self.assertNotIn("**Main Question:**", requests[3][2])
        self.assertIn("different choice", requests[-1][1])
        sub = ends["1"][0]
        self.assertEqual(sub["cited_docids"], ["14", "77", "914"])
        self.assertEqual(sub["corpus_valid_cited_docids"], ["14", "77"])
        self.assertIn("bogus", sub["raw_finish"])
        self.assertEqual(sub["tool_counts"], {"search": 0, "get_document": 0})
        provenance = {entry["docid"]: entry for entry in sub["citation_provenance"]}
        self.assertEqual(provenance["14"]["first_document_read"], "0")
        self.assertFalse(provenance["14"]["read_in_this_subtask"])
        self.assertIsNone(provenance["77"]["first_document_read"])
        self.assertEqual(provenance["77"]["first_returned_in_search"], "0")
        self.assertIsNone(provenance["914"]["first_returned_in_search"])
        self.assertFalse(provenance["914"]["exists_in_corpus"])
        self.assertEqual(
            sum(kind == "search_tool_observation" for kind, _ in events), 2
        )


if __name__ == "__main__":
    unittest.main()
