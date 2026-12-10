import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from full_context.actor_client import Context
from full_context.adapters import search_mage as search
from full_context.runner import run_chain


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
    def setUp(self):
        try:
            search.load_mage_module("websearch", "search_mage_agent")
        except ModuleNotFoundError as error:
            if error.name in {"faiss", "openai", "pydantic", "numpy"}:
                self.skipTest(f"Search worker dependency missing: {error.name}")
            raise

    def replay(self, first_answer, second_answer, docid, evidence):
        events, ends, requests = [], {}, []

        def finish(answer, references):
            response = f"answer: {answer}; docids: [{', '.join(references)}]"
            return "Finish[" + json.dumps({"response": response}) + "]"

        script = iter(
            [
                'search[{"query":"submitted keywords"}]',
                "get_document[" + json.dumps({"docid": docid}) + "]",
                finish(first_answer, [docid]),
                finish(second_answer, [docid, "77", "914", "bogus"]),
                finish("final choice", [docid]),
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
            return json.dumps({"docid": docid, "text": evidence})

        env = SimpleNamespace(
            search_top_k=10,
            snippet_max_chars=512,
            search=lambda query: json.dumps(
                [
                    {"docid": docid, "snippet": "evidence stub"},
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
        return events, ends, requests, document_lookups

    def test_react_visibility_citations_and_submissions(self):
        events, ends, requests, document_lookups = self.replay(
            "first choice", "different choice", "14", "actual read"
        )
        self.assertTrue(all(request[-1] is True for request in requests))
        first_prompt = requests[0][1]
        self.assertIn("global objective", first_prompt)
        self.assertNotIn("unseen later clue", first_prompt)
        self.assertNotIn("Store", first_prompt)
        self.assertIn("Try a different subset.", first_prompt)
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

    def test_rendered_prompts_match_upstream_except_static_store_instructions(self):
        edits = [
            ("- Store brief notes for failed searches and each document you read, whether relevant or not.\n", ""),
            (" Store this failed query and try a different subset.", " Try a different subset."),
            (" Store this irrelevant document.", ""),
            (" Store this finding.", ""),
        ]
        args = ("first choice", "different choice", "14", "actual read")
        _, _, actual, _ = self.replay(*args)

        def original_prompts(agent, env):
            role, constraint = search.role_and_constraint(agent)
            return role, constraint, search.baseline_examples(agent, env=env)

        with patch.object(search, "baseline_prompts", side_effect=original_prompts):
            _, _, upstream, _ = self.replay(*args)
        self.assertEqual(len(actual), len(upstream))
        for adapted, original in zip(actual, upstream, strict=True):
            expected = original[1]
            for old, new in edits:
                self.assertEqual(expected.count(old), 1)
                expected = expected.replace(old, new)
            self.assertEqual(adapted[1], expected)
            self.assertEqual(adapted[2:], original[2:])

    def test_bad_finish_then_valid_finish_share_one_real_actor_attempt(self):
        replies = iter([
            'Finish[{"response":{"answer":"first"}}]',
            'get_document[{"docid":{"docid":7309}}]',
            'Finish[{"response":"answer: first; docids: [7309]"}]',
            'Finish[{"response":"answer: final; docids: []"}]',
        ])
        requests = []
        def post(ctx, url, payload):
            if url.endswith("/tokenize"):
                return {"count": 1, "tokens": [3], "max_model_len": 131072}
            requests.append((ctx.active, payload["messages"][-1]["content"]))
            return {"usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    "prompt_token_ids": [3], "choices": [{"message": {"content": next(replies)}}]}

        row = {"questions": ["first clue", "final puzzle"], "answers": ["first", "final"]}
        env = SimpleNamespace(search_top_k=10, snippet_max_chars=512,
                              get_document=Mock(return_value='{"docid":"7309","text":"observed"}'))
        with TemporaryDirectory() as tmp, patch.object(Context, "_post", new=post), \
                patch.object(search, "environment", return_value=env), \
                patch.object(search, "load_rows", return_value={"7": row}):
            folder = Path(tmp) / "7"
            result = run_chain(search, folder, "7", ["0", "1"], 30)
            self.assertIsNotNone(result)
            self.assertEqual(result["outcomes"], {"0": 1, "1": 1})
            attempts = [path for path in folder.glob("attempt-*") if path.is_dir()]
            self.assertEqual([path.name for path in attempts], [result["actor_attempt"]])
            with gzip.open(attempts[0] / "trace.jsonl.gz", "rt", encoding="utf-8") as stream:
                records = [json.loads(line) for line in stream]
        self.assertEqual([sid for sid, _ in requests], ["0", "0", "0", "1"])
        for _, prompt in requests[1:]:
            self.assertIn("Wrong action parameters:", prompt)
        actions = [row for row in records if row["kind"] == "mage_action"]
        self.assertEqual([r["input_status"] for r in actions], ["invalid_parameters"] + ["dispatched"] * 3)
        raw = next(row["response"] for row in records if row["kind"] == "actor_response")
        self.assertEqual(raw["choices"][0]["message"]["content"], 'Finish[{"response":{"answer":"first"}}]')
        env.get_document.assert_called_with("7309")

    def test_search_wire_keeps_visible_actions_and_discards_prior_hidden_reasoning(self):
        visible_think = 'Think[{"response": "compare the atlas entries. Store this finding."}]'
        search_action = 'search[{"query": "atlas entries"}]'
        read = 'get_document[{"docid": "7309"}]'
        finish = 'Finish[{"response": "answer: early atlas; docids: [7309]"}]'
        replies = [
            {"content": visible_think, "reasoning": "private-first"},
            {"content": "<think>private-second</think>" + search_action},
            {"content": read, "reasoning_content": "private-third"},
            {"content": "<think>private-finish</think>" + finish},
            {"content": 'Finish[{"response": "answer: later atlas; docids: [7309]"}]'},
        ]
        row = {"questions": ["first atlas clue", "final atlas question"],
               "answers": ["gold-first-secret", "gold-final-secret"]}
        env = SimpleNamespace(
            search_top_k=10, snippet_max_chars=512,
            search=lambda query: json.dumps([{"docid": "7309", "snippet": "a cobalt entry"}]),
            get_document=lambda docid: json.dumps({"docid": docid, "text": "a cobalt-page passage"}),
        )
        wire = []
        with TemporaryDirectory() as tmp:
            ctx = Context(tmp, ["0", "1"], 30)

            def post(url, payload):
                if url.endswith("/tokenize"):
                    return {"count": 2, "tokens": [30, 40], "max_model_len": 131072}
                self.assertTrue(url.endswith("/chat/completions"))
                reply = replies[len(wire)]
                wire.append((ctx.active, payload))
                return {
                    "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
                    "prompt_token_ids": [30, 40],
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", **reply}}],
                }

            with (patch.object(search, "environment", return_value=env),
                  patch.object(search, "load_rows", return_value={"42": row}),
                  patch.object(ctx, "_post", side_effect=post)):
                search.run(ctx, "42")
            with gzip.open(Path(tmp) / "trace.jsonl.gz", "rt", encoding="utf8") as stream:
                trace = [json.loads(line) for line in stream]

        self.assertEqual([sid for sid, _ in wire], ["0", "0", "0", "0", "1"])
        self.assertEqual(
            [event["response"]["choices"][0]["message"] for event in trace
             if event["kind"] == "actor_response"],
            [{"role": "assistant", **reply} for reply in replies],
        )
        blocks = []
        for _, payload in wire:
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": True})
            self.assertNotIn("stop", payload)
            self.assertEqual([m["role"] for m in payload["messages"]], ["system", "user"])
            for message in payload["messages"]:
                self.assertEqual(set(message), {"role", "content"})
                for hidden in ("private-", "<think>", "</think>", "gold-first-secret", "gold-final-secret"):
                    self.assertNotIn(hidden, message["content"])
            _, delimiter, execution = payload["messages"][1]["content"].partition("\n[Execution]\nTask:")
            self.assertTrue(delimiter)
            blocks.append(execution)
        self.assertIn("Action:" + visible_think, blocks[1])
        self.assertIn("a cobalt entry", blocks[2])
        self.assertIn("a cobalt-page passage", blocks[3])
        for visible in (visible_think, search_action, read, finish, "a cobalt entry", "a cobalt-page passage"):
            self.assertIn(visible, blocks[4])
        self.assertEqual(ctx.submissions["0"]["raw_finish"], "answer: early atlas; docids: [7309]")

    def test_static_instruction_is_independent_of_prior_submissions(self):
        # Change the observed document and both earlier answers. This checks
        # both the intermediate and final candidate-prompt branches.
        variants = [
            ("Harbor Ada", "Willow Ada", "74123", "the north map says willow"),
            ("Mesa Pax", "Juniper Pax", "86432", "the west map says juniper"),
        ]
        static_instructions = {"1": [], "2": []}
        histories = {"1": [], "2": []}
        for first, middle, docid, evidence in variants:
            _, ends, requests, _ = self.replay(first, middle, docid, evidence)
            for sid in ("1", "2"):
                with self.subTest(docid=docid, subtask=sid):
                    _, prompt, history, current_trace, _ = next(
                        request for request in requests if request[0] == sid
                    )
                    self.assertEqual(current_trace, "")
                    _, delimiter, execution = prompt.partition("\n[Execution]\nTask:")
                    self.assertTrue(delimiter)
                    self.assertTrue(history and execution.startswith(history))
                    static = execution[len(history):]
                    histories[sid].append(history)
                    static_instructions[sid].append(static.encode("utf-8"))
                    self.assertIn("global objective", static)
                    if sid == "1":
                        self.assertIn("unseen later clue", static)
                    self.assertTrue(static.endswith("Action:"))
                    self.assertNotIn("current clue", static)
                    for token in ("Answered sub-questions", "Your Answer:", "(docs:",
                                  "current candidate", "prior candidate", "Rejected answers",
                                  first, middle, docid, evidence):
                        self.assertNotIn(token, static)
                    for prior in range(int(sid)):
                        self.assertIn(ends[str(prior)][1]["mage_react_trace"], history)
                    for token in ("Action:search[", "Action:get_document[", "Observation:",
                                  evidence, docid, "Action:Finish[", first):
                        self.assertIn(token, history)
                    if sid == "2":
                        self.assertIn(middle, history)
        for sid in ("1", "2"):
            with self.subTest(subtask=sid):
                self.assertNotEqual(*histories[sid])
                self.assertEqual(*static_instructions[sid])


if __name__ == "__main__":
    unittest.main()
