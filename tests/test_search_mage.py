import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from full_context.adapters import search_mage as search


class SearchScoreTests(unittest.TestCase):
    def test_bundle_gold_native_matching_and_frozen_score_coverage(self):
        ctx = SimpleNamespace(event=Mock())
        row = {"answers": [" A ", "B"]}
        submissions = {"0": {"answer": "A"}, "1": {"answer": "EMPTY_ANSWER"}}
        matcher = SimpleNamespace(
            extract_exact_answer=str.strip, answer_matches=Mock(side_effect=str.__eq__)
        )
        with (
            patch.object(search, "load_rows", return_value={"42": row}),
            patch.object(search, "load_mage_module", return_value=matcher),
        ):
            result = search.score(ctx, "42", submissions)
            matcher.answer_matches.assert_any_call("EMPTY_ANSWER", "B")
            self.assertEqual(matcher.answer_matches.call_count, 2)
            with self.assertRaisesRegex(
                ValueError, "Missing Search subtask result for 42/1"
            ):
                search.score(ctx, "42", {"0": submissions["0"]})
        self.assertEqual(result["outcomes"], {"0": 1, "1": 0})
        self.assertEqual(
            result["answer_pairs"], {"0": ["A", "A"], "1": ["B", "EMPTY_ANSWER"]}
        )
        self.assertEqual(result["scorer"], "mage-match")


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

        document_lookups = []

        def get_document(docid):
            document_lookups.append(docid)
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
        self.assertIn("Store this failed query", first_prompt)
        self.assertNotIn("Information Stored.", first_prompt)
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
        # One actual read, then all numeric citations checked at each Finish.
        self.assertEqual(document_lookups, ["14", "14", "14", "77", "914", "14"])
        self.assertEqual(
            [event["name"] for kind, event in events if kind == "mage_action"
             and event["name"] in ("search", "get_document")], ["search", "get_document"]
        )


if __name__ == "__main__":
    unittest.main()
