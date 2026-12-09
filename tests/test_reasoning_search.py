import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from full_context.adapters import reasoning, search, search_prepare
from full_context.adapters.upstream_components import (
    reasoning_protocol,
    search_handler_type,
)


class Ctx:
    def __init__(self):
        self.forced_zero = set()
        self.logs = []
        self.last_finish_reason = "stop"

    def event(self, kind, **fields):
        self.logs.append((kind, fields))


class Tests(unittest.TestCase):
    @unittest.skipUnless(
        (
            Path(os.environ.get("MEMORYARENA_ROOT", "/workspace/MemoryArena"))
            / "agent/math.py"
        ).is_file(),
        "requires the pinned MemoryArena checkout",
    )
    def test_runtime_components_match_original_protocol(self):
        system, tools, helper_messages = reasoning_protocol()

        def digest(data):
            return hashlib.sha256(data.encode()).hexdigest()

        self.assertEqual(
            digest(system),
            "cbb18ff44a88d0632cf6a945e622838952359eda445412526f17ccb3474e7ca4",
        )
        self.assertEqual(
            digest(json.dumps(tools, sort_keys=True)),
            "18b3d8f34cf154233ce60871f8cc127a59bd122e8f058552e622305cfc040e44",
        )
        self.assertEqual(
            digest(json.dumps(helper_messages("probe"), sort_keys=True)),
            "9f21b05a39febe750dacaecf637c3b88bc77ece678a3e454e34dd604e054e952",
        )
        backend = SimpleNamespace(
            search_description=lambda k: "find",
            get_document_description=lambda: "read",
            search=lambda query, k, allowed_docids=None: [
                {"docid": "17", "text": query}
            ],
            get_document=lambda key: {"docid": key, "text": "source"},
        )
        handler = search_handler_type(object)(backend, k=10)
        self.assertEqual(
            [t["function"]["name"] for t in handler.get_tool_definitions()],
            ["search", "get_document"],
        )
        self.assertEqual(
            json.loads(handler.execute_tool("search", {"query": "probe"})),
            [{"docid": "17", "snippet": "probe"}],
        )
        self.assertEqual(
            json.loads(handler.execute_tool("get_document", {"docid": "17"})),
            {"docid": "17", "text": "source"},
        )

    def test_strict_verdict(self):
        self.assertEqual(reasoning.parse_verdict("**CORRECT** — equivalent"), 1)
        self.assertEqual(reasoning.parse_verdict("Verdict: INCORRECT\n..."), 0)
        self.assertIsNone(reasoning.parse_verdict("Unable to decide."))
        self.assertIsNone(reasoning.parse_verdict("CORRECT or INCORRECT"))
        self.assertIsNone(reasoning.parse_verdict("CORRECT / INCORRECT"))
        self.assertIsNone(reasoning.parse_verdict("INCORRECT\nVerdict: CORRECT"))
        self.assertEqual(
            reasoning.parse_verdict(
                "**Verdict:** CORRECT — the other answer was incorrect."
            ),
            1,
        )

    def test_local_search_judge_requires_its_dedicated_field(self):
        self.assertIsNone(search.local_verdict("incorrect: yes"))
        self.assertIsNone(search.local_verdict("correct: yes\ncorrect: no"))
        self.assertIsNone(search.local_verdict("correct: yes or no"))
        self.assertEqual(
            search.local_verdict(
                "reasoning: correct: yes was quoted\n**correct:** no."
            ),
            0,
        )

    def test_reasoning_judge_accumulation_window_and_missing(self):
        row = dict(
            questions=list("ABCD"),
            answers=list("abcd"),
            backgrounds=["A", "B", "A", "C"],
        )
        module = SimpleNamespace(
            MathEnvironment=SimpleNamespace(_strip_latex_preamble=lambda b: b),
            JUDGE_USER_TEMPLATE="{question}|{background}|{reference}|{predicted}",
            JUDGE_SYSTEM_PROMPT="judge",
        )
        calls = []
        ctx = Ctx()
        ctx.forced_zero = {"1"}

        def judge(messages, *, subtask):
            calls.append(messages[-1]["content"])
            return "CORRECT" if len(calls) == 1 else "no verdict"

        ctx.judge = judge
        with (
            patch.object(reasoning, "row_for", return_value=row),
            patch.object(reasoning, "judge_module", return_value=module),
        ):
            scores = reasoning.score(
                ctx, "original", {"0": "ans", "1": None, "2": "ans"}, "math"
            )
        self.assertEqual(scores["outcomes"], {"0": 1, "1": 0, "2": None, "3": None})
        self.assertEqual(calls, ["A|A|a|ans", "C|A\n\nB|c|ans"])
        self.assertNotIn("judge", str(ctx.__dict__.get("messages", "")))

    def test_search_real_sqlite_and_official_document_id(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            corpus = root / "corpus.jsonl"
            corpus.write_text(
                '{"docid":"7","text":"Mars has two moons."}\n{"docid":"9","text":"Venus."}\n'
            )
            digest = hashlib.sha256(corpus.read_bytes()).hexdigest()
            (root / "corpus.sha256").write_text(digest)
            search_prepare.build_fts(root, digest)
            backend = search.BM25(root)
            try:
                self.assertEqual(backend.search("moons?", 10)[0]["docid"], "7")
                self.assertEqual(
                    backend.get_document("7")["text"], "Mars has two moons."
                )
                self.assertEqual(backend.search('" AND fruits', 10), [])
                self.assertIsNone(backend.get_document("1"))
            finally:
                backend.connection().close()

    def test_search_native_tool_history_across_subtasks(self):
        ctx = Ctx()
        ctx.messages = []
        snapshots = []
        submissions = {}

        def call(i, name, arguments):
            return {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": i,
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
            }

        canned = iter(
            [
                call("call1", "search", {"query": "Mars"}),
                call("call2", "get_document", {"docid": "17"}),
                call("call3", "search", {"not_a_query": "Mars"}),
                {"role": "assistant", "content": "I saw two moons."},
                {"role": "assistant", "content": "two"},
            ]
        )

        def ask(messages, tools):
            snapshots.append(copy.deepcopy(messages))
            return next(canned)

        ctx.ask = ask
        ctx.begin = lambda i: None
        ctx.end = lambda i, submission, **kw: submissions.update({i: submission})
        handler = SimpleNamespace(
            get_tool_definitions=lambda: [],
            execute_tool=lambda name, args: '[{"docid":"17","snippet":"Two moons."}]'
            if name == "search"
            else '{"docid":"17","text":"Mars has two moons."}',
        )
        row = {
            "questions": ["Find the planet", "Count the moons"],
            "answers": ["gold answer", "secret gold"],
        }
        fmt = SimpleNamespace(format_query=lambda q, t: q)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "corpus.sha256").write_text("fixture")
            with (
                patch.object(search, "data_dir", return_value=d),
                patch.object(search, "handler", return_value=handler),
                patch.object(search, "prompts", return_value=fmt),
                patch.object(search, "load_rows", return_value={"0": row}),
            ):
                search.run(ctx, "0")
        self.assertEqual(snapshots[1][-1]["tool_call_id"], "call1")
        self.assertEqual(snapshots[2][-1]["tool_call_id"], "call2")
        self.assertEqual(snapshots[4][: len(snapshots[2])], snapshots[2])
        self.assertIn("Mars has two moons.", str(snapshots[4]))
        self.assertEqual(submissions["0"]["tool_counts"]["search"], 2)
        self.assertNotIn("secret gold", str(snapshots))
        self.assertEqual(submissions["0"]["retrieved_docids"], ["17", "17"])

    def test_search_qwen_scoring_no_external_request_and_final_count(self):
        row = dict(questions=["early", "final"], answers=["hint", "bundle response"])
        ctx = Ctx()
        captured = []

        def judge(messages, *, subtask):
            captured.append(messages[-1]["content"])
            return "correct: yes"

        ctx.judge = judge
        protocol = SimpleNamespace(
            create_judge_prompt=lambda q, a, r: "|".join([q, a, r]),
            parse_judge_response=lambda r: dict(correct=True, parse_error=False),
        )
        saved = {
            str(i): {
                "answer": f"a{i}",
                "tool_counts": {"search": i + 1},
                "retrieved_docids": [],
            }
            for i in range(2)
        }
        with (
            patch.dict(os.environ, {"MEMORYARENA_SEARCH_SCORER": "qwen"}),
            patch.object(search, "grader", return_value=protocol),
            patch.object(search, "load_rows", return_value={"11": row}),
            patch.object(
                search,
                "references",
                return_value={"final": {"query_id": "254", "answer": "oracle"}},
            ),
        ):
            result = search.score(ctx, "11", saved)
        self.assertEqual(result["outcomes"], {"0": 1, "1": 1})
        self.assertEqual(captured, ["early|a0|hint", "final|a1|oracle"])
        self.assertEqual(result["search_calls"], 2)
        self.assertEqual(result["all_subtask_search_calls"], 3)


if __name__ == "__main__":
    unittest.main()
