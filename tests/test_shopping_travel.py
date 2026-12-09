"""CPU controls with official prompts/scorers and scripted actors; no model calls."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from full_context.adapters import shopping, travel
from full_context.shopping_server import SessionGoals


class Context:
    def __init__(self, directory, ask):
        self.messages, self.submissions, self.events = [], {}, []
        self.directory = Path(directory)
        self.forced_zero = set()
        self.ask = ask

    def begin(self, sid):
        self.sid = sid

    def end(self, sid, val):
        self.submissions[sid] = val

    def event(self, kind, **entries):
        self.events.append((kind, entries))


class DomainControls(unittest.TestCase):
    def test_shopping(self):
        from types import SimpleNamespace
        from env.env_systems.web_shopping_env.runtime.reward_helpers import CatalogLookup
        world_module = "env.env_systems.web_shopping_env.webshop_plus_client"
        from env.env_systems.web_shopping_env.runtime.runner.task_files import _reconstruct_task_def_from_hf_row
        row = next(iter(shopping._rows().values()))
        task = _reconstruct_task_def_from_hf_row(row)
        gold = task["steps"][0]["target_asin"]
        asks = []
        def act(messages):
            asks.append(json.dumps(messages))
            return {"role":"assistant","content":"click[Buy Now]"}
        class World:
            def __init__(self, **kwargs):
                assert kwargs["enable_feedback"] is False
                self.info = json.loads(Path(kwargs["task_file"]).read_text(encoding="utf8"))
            def reset(self, seed): pass
            def observe(self): return self.info["agent_instruction"]
            def step(self, action):
                self.last_purchased_asin = gold if self.info["steps"][0]["step"] == 1 else "WRONG_ASIN"
                self.last_purchased_price = 10.0
                self.purchased_asins = [self.last_purchased_asin]
                return SimpleNamespace(state="Purchased item: " + self.last_purchased_asin, done=True)
            def close(self): pass
        inventory = CatalogLookup(category_by_asin={}, name_by_asin={})
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ, MEMORYARENA_WEBSHOP_DATA_ROOT=td):
            ctx = Context(td, act)
            with patch(world_module+".WebshopPlusEnvClient", World):
                shopping.run(ctx, str(row["id"]))
            self.assertIn("Purchased item: " + gold, asks[1])
            self.assertNotIn("Ground Truth answer", asks[1])
            self.assertNotIn(task["steps"][1]["target_asin"], asks[1])
            with patch.object(shopping, "_score_assets", return_value=({}, inventory)):
                result = shopping.score(ctx,str(row["id"]),ctx.submissions)
            self.assertEqual(result["outcomes"]["1"], 1)
            self.assertEqual(result["outcomes"]["2"], 0)

    def test_travel(self):
        from run_travel import format_person_plan
        from env.env_systems.travel_planner_env.data_loader import _convert_row
        row = _convert_row(next(iter(travel._groups().values())))
        first = row["questions"][0]
        good = format_person_plan(first["name"],row["answers"][0]["daily_plans"])
        with tempfile.TemporaryDirectory() as td, patch.object(travel, "_db") as db:
            def act(messages, tools):
                self.assertTrue(tools)
                if ctx.sid == "1" and messages[-1]["role"] != "tool":
                    return {"role":"assistant","tool_calls":[{"id":"round-1-city","type":"function",
                            "function":{"name":"CitySearch","arguments":'{"state":"Alabama"}'}}]}
                if ctx.sid == "1":
                    self.assertEqual(messages[-1]["tool_call_id"], "round-1-city")
                    self.assertEqual(messages[-1]["content"], "Birmingham")
                    return {"role":"assistant","content":good}
                self.assertIn(good,[m.get("content") for m in messages])
                return {"role":"assistant","content":"malformed final answer"}
            ctx = Context(td, act)
            db.return_value.execute.return_value = "Birmingham"
            travel.run(ctx, str(row["id"]))
            self.assertEqual(travel._visible_call({"function":{"name":"CitySearch","arguments":"{"}},db.return_value),
                             "Error: invalid JSON arguments for CitySearch")
            self.assertEqual(db.return_value.execute.call_count,1)
            last = str(row["questions"][-1]["round_idx"])
            del ctx.submissions[last]
            ctx.forced_zero.add(last)
            result = travel.score(ctx,str(row["id"]),ctx.submissions)
            self.assertEqual(result["outcomes"]["1"],1)
            self.assertEqual(result["outcomes"]["2"],0)
            records=json.loads((Path(td)/"travel_submission.jsonl").read_text(encoding="utf8"))
            self.assertEqual(len(records["persons"]),len(row["questions"]))
            self.assertIsNone(records["persons"][-1]["plan"])

    def test_travel_grades_latest_named_block_and_preserves_window_zeros(self):
        from env.env_systems.travel_planner_env.data_loader import _convert_row
        from run_travel import format_person_plan

        row = _convert_row(next(iter(travel._groups().values())))
        first, second = row["questions"][:2]
        last = row["questions"][-1]
        ids = [str(p["round_idx"]) for p in row["questions"]]
        self.assertGreater(len(ids), 2)
        text1 = f"=== {first['name']}'s Plan ===\nDay 1:\nBreakfast: wrong"
        revised = format_person_plan(first["name"], row["answers"][0]["daily_plans"])
        own = format_person_plan(second["name"], row["answers"][1]["daily_plans"])
        unrun = format_person_plan(last["name"], row["answers"][-1]["daily_plans"])
        submitted = {i: {"text": "", "stop": "empty_answer"} for i in ids[:-1]}
        submitted[ids[0]]["text"] = text1
        submitted[ids[1]]["text"] = "\n\n".join([revised, own, unrun])
        frozen_raw = json.dumps(submitted, ensure_ascii=False)
        with tempfile.TemporaryDirectory() as td:
            ctx = Context(td, None)
            ctx.forced_zero.add(ids[-1])
            result = travel.score(ctx, str(row["id"]), submitted)
            artifact = json.loads((Path(td) / "travel_submission.jsonl").read_bytes())
        self.assertEqual(json.dumps(submitted, ensure_ascii=False), frozen_raw)
        self.assertEqual(result["outcomes"][ids[0]], 1)
        self.assertEqual(result["details"][ids[0]]["own_turn_full_pass"], 0)
        self.assertTrue(result["details"][ids[0]]["final_plan_differs_from_own_turn"])
        self.assertEqual(result["outcomes"][ids[1]], 1)
        self.assertIsNone(artifact["persons"][-1]["plan"])
        self.assertEqual(result["outcomes"][ids[-1]], 0)

    def test_shared_world_goal_isolation(self):
        original=[{"instruction_text":"same", "attributes":["x"]}]
        a=SessionGoals(original)[0]
        a["instruction_text"]="user's action"
        a["attributes"].append("new")
        self.assertEqual(SessionGoals(original)[0],{"instruction_text":"same","attributes":["x"]})

    def test_official_receipt_url(self):
        url="http://127.0.0.1:3000/done/0/B000123456/{}"
        self.assertEqual(shopping._receipt_url(url).split("/done/")[1].split("/")[0],"B000123456")
        for path in ("/done/B000123456/{}", "/item_page/0/B000123456/foo/1/{}"):
            self.assertEqual(shopping._receipt_url(path), path)

    def test_receipt_uses_product_price_even_below_one_dollar(self):
        from env.env_systems.web_shopping_env.webshop_plus_client import WebshopPlusEnvClient, WebshopEnvClient
        from env.env_systems.web_shopping_env.runtime.controller.types import StepOutput

        state = {"url": "http://localhost/done/0/B07HKMW1LT/{}", "html": "option costs $250"}
        with patch.object(WebshopPlusEnvClient, "__init__", return_value=None):
            client = shopping.make_client()
        with patch.object(WebshopEnvClient, "_get", return_value=state):
            for displayed, expected in [("$0.01", 0.01), ("$8.11", 8.11), ("$8.11 to $15.00", 8.11)]:
                with self.subTest(displayed=displayed):
                    obs = f"Instruction: [SEP] Budget $70 [SEP] Item [SEP] Price: {displayed} [SEP] Rating: 4.5"
                    client._track_price_from_obs(obs)
                    receipt = client._extract_purchase_info_from_env()
                    self.assertEqual((receipt["asin"],receipt["price"]), ("B07HKMW1LT",expected))
            client._track_price_from_obs("Instruction: [SEP] Budget $70 [SEP] Item with $5 coupon")
            client.purchased_asins, client.purchased_prices = [], []
            bad = StepOutput(state="raw score [Error: Could not extract purchase information]", done=False, reward=0.)
            with patch.object(WebshopPlusEnvClient,"step",return_value=bad):
                result = client.step("click[Buy Now]")
            self.assertTrue(result.done)
            self.assertIn("price unknown",result.state)
            self.assertNotIn("raw score",result.state)
            self.assertEqual(client.last_purchased_asin,"B07HKMW1LT")
            self.assertIsNone(client.last_purchased_price)


if __name__ == "__main__":
    unittest.main()
