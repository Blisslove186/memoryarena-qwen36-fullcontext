"""Use the official split-product WebShop runtime and its offline attribute scorer."""

from functools import lru_cache
import json
import os
from pathlib import Path
import re
import sys
from threading import Lock
from urllib.parse import urlsplit, urlunsplit


@lru_cache(maxsize=1)
def _rows():
    path = Path(os.environ["MEMORYARENA_TASK_ROOT"]) / "bundled_shopping/data.jsonl"
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(s) for s in stream if s.strip()]
    result = {str(row["id"]): row for row in rows}
    if len(result) != len(rows) or any(
        len(r["questions"]) != len(r["answers"]) for r in rows
    ):
        raise ValueError("Duplicate shopping task ID or question/answer count mismatch")
    return result


def catalog():
    return {
        key: [str(i) for i in range(1, len(row["questions"]) + 1)]
        for key, row in _rows().items()
    }


def _receipt_url(url):
    # SimServer.done creates /done/<session>/<asin>/<options>. The stock
    # wrapper reads the *first* component after /done/ as the purchased ASIN.
    parts = urlsplit(url)
    match = re.fullmatch(r"/done/[^/]+/([A-Za-z0-9]{10})/(.*)", parts.path)
    if match:
        parts = parts._replace(path=f"/done/{match[1]}/{match[2]}")
        return urlunsplit(parts)
    return url


def make_client(**kwargs):
    from env.env_systems.web_shopping_env.webshop_plus_client import (
        WebshopPlusEnvClient,
    )

    class ReceiptClient(WebshopPlusEnvClient):
        def _track_price_from_obs(self, obs):
            # The product template places the "Price:" field immediately before
            # "Rating:". Other dollar amounts may belong to the task's budget.
            parts = [part.strip() for part in obs.split("[SEP]")]
            self.current_viewing_price = None
            for field, following in zip(parts, parts[1:]):
                if not following.startswith("Rating:"):
                    continue
                price = re.fullmatch(
                    r"Price:\s*\$\s*([\d,]+(?:\.\d+)?)(?:\s+to\s+\$[\d,.]+)?",
                    field,
                )
                if price:
                    self.current_viewing_price = float(price[1].replace(",", ""))
                    break

        def _get(self, path):
            state = super()._get(path)
            if path == "state" and isinstance(state, dict) and state.get("url"):
                url = _receipt_url(state["url"])
                if url != state["url"]:
                    # The official done template has ASIN/options/reward but no
                    # item price. Do not parse its unrelated numbers as prices.
                    return {**state, "url": url, "html": ""}
            return state

        def step(self, action):
            from env.env_systems.web_shopping_env.runtime.controller.types import StepOutput

            result = super().step(action)
            if not result.state.endswith("[Error: Could not extract purchase information]"):
                return result
            state = self._get("state")
            done = re.fullmatch(r"/done/([A-Za-z0-9]{10})/.*", urlsplit(state["url"]).path)
            if not done or self.current_viewing_price is not None:
                return result
            # Our environment contains exactly one required purchase per session.
            # A confirmed checkout without a displayed price still has a valid ASIN.
            asin = done[1]
            self.episode_done = True
            self.last_purchased_asin, self.last_purchased_price = asin, None
            self.purchased_asins.append(asin)
            self.purchased_prices.append(None)
            return StepOutput(
                state=f"WEBSHOPPLUS TASK COMPLETED\nPurchase #1: {asin} (price unknown)",
                done=True, reward=0.0,
            )

    return ReceiptClient(**kwargs)


def run(ctx, chain_id):
    from agent.webshop import DEFAULT_SYSTEM_PROMPT, ACTION_PATTERN
    from run_shopping import build_conversation_start_messages
    from env.env_systems.web_shopping_env.runtime.runner.task_files import (
        _reconstruct_task_def_from_hf_row,
        build_single_step_task,
        build_instruction_for_step,
        split_agent_instruction,
    )
    from env.env_systems.web_shopping_env.runtime.runner.summary_parse import (
        extract_product_name_from_text,
        index_conversation_by_asin,
    )
    from env.env_systems.web_shopping_env.runtime.controller.types import ActionFormat

    row = _rows()[chain_id]
    task = _reconstruct_task_def_from_hf_row(row)
    prefix, sections = split_agent_instruction(task["agent_instruction"])
    root = Path(os.environ["MEMORYARENA_WEBSHOP_DATA_ROOT"])
    ctx.messages.append({"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    for item in build_conversation_start_messages("react"):
        ctx.messages.append({"role": item["role"], "content": item["content"]})
    for idx, step in enumerate(task["steps"]):
        sid = str(step["step"])
        ctx.begin(sid)
        # Earlier actions, receipts and observations are already in ctx.messages.
        # Never inject stock feedback_map entries, which contain correctness and target ASINs.
        instruction = build_instruction_for_step(
            prefix, sections, idx + 1, {}, include_history=False
        )
        instruction = instruction.replace(
            "use the ground-truth items in Purchase History as references",
            "use your earlier purchases in this conversation as references",
        )
        one = build_single_step_task(task, idx, instruction)
        env_input = ctx.directory / f"shopping-env-{sid}.json"
        env_input.write_text(json.dumps(one, ensure_ascii=False), encoding="utf-8")
        client = make_client(
            env_server_base=os.environ.get(
                "MEMORYARENA_SHOP_URL", "http://127.0.0.1:36004"
            ),
            data_len=1,
            task_file=str(env_input),
            action_format=ActionFormat.REACT,
            timeout=900,
            max_rounds=60,
            enable_feedback=False,
            product_catalog_dir=str(root / "product_catalog"),
            domain_data_path=str(root / "domain_data.json"),
        )
        try:
            client.reset(0)
            first_message = len(ctx.messages)
            ctx.messages.append({"role": "user", "content": client.observe()})
            stop = "step_limit"
            for _ in range(60):
                message = ctx.ask(ctx.messages)
                ctx.messages.append(message)
                raw = (message.get("content") or "").strip()
                matched = ACTION_PATTERN.search(raw)
                action = matched.group(1).strip() if matched else raw
                result = client.step(action)
                ctx.event(
                    "shopping_step",
                    action=action,
                    observation=result.state,
                    done=result.done,
                )
                if any(
                    marker in result.state
                    for marker in (
                        "[Error: Could not extract purchase information]",
                        "Your score (min 0.0, max 1.0)",
                        "because the Ground Truth answer is:",
                    )
                ):
                    raise RuntimeError(
                        "Shopping returned a raw grading/failed-receipt page; see diagnostic trace"
                    )
                ctx.messages.append({"role": "user", "content": result.state})
                if result.done:
                    stop = "purchased" if client.purchased_asins else "environment_exit"
                    break
            asin = client.last_purchased_asin
            names = (
                index_conversation_by_asin(ctx.messages[first_message:]) if asin else {}
            )
            name = (
                extract_product_name_from_text(asin, names.get(asin, ""))
                if asin
                else None
            )
            ctx.end(
                sid,
                {
                    "purchased_asin": asin,
                    "purchased_name": name,
                    "purchased_price": client.last_purchased_price,
                    "stop": stop,
                },
            )
        finally:
            primary_error = sys.exc_info()[1]
            try:
                client.close()
            except Exception as error:
                if primary_error is None:
                    raise
                ctx.event("shopping_session_cleanup_error", error=str(error))


_cache_lock = Lock()


@lru_cache(maxsize=1)
def _score_assets(root):
    import ijson
    from env.env_systems.web_shopping_env.runtime.reward_helpers import load_catalog

    catalog_dir = root / "product_catalog"
    if not any(catalog_dir.glob("*.json")):
        raise FileNotFoundError(catalog_dir)
    # Same ASIN -> name/title/small_description precedence as upstream hydrate_step_summary.
    # Store only the title, instead of retaining all 1.18M raw product dictionaries.
    titles = {}
    with (root / "items_shuffle.json").open("rb") as stream:
        for product in ijson.items(stream, "item"):
            if product.get("asin"):
                titles[product["asin"]] = (
                    product.get("name")
                    or product.get("title")
                    or product.get("small_description")
                )
    if not titles:
        raise ValueError("Empty Shopping product database")
    return titles, load_catalog(catalog_dir)


def score(ctx, chain_id, submissions):
    from env.env_systems.web_shopping_env.compute_reward import compute_reward_for_step
    from env.env_systems.web_shopping_env.runtime.runner.task_files import (
        _reconstruct_task_def_from_hf_row,
    )

    task = _reconstruct_task_def_from_hf_row(_rows()[chain_id])
    with _cache_lock:
        titles, inventory = _score_assets(
            Path(os.environ["MEMORYARENA_WEBSHOP_DATA_ROOT"])
        )
    details, outcomes, rewards = {}, {}, {}
    for gt in task["steps"]:
        sid = str(gt["step"])
        if sid not in submissions and sid not in ctx.forced_zero:
            raise ValueError(f"Missing shopping submission for {chain_id}/{sid}")
        data = {} if sid in ctx.forced_zero else dict(submissions[sid] or {})
        data["step"] = int(sid)
        data["target_name"] = titles.get(gt["target_asin"]) or gt["step_description"]
        # summarize_step_artifact prefers the full catalogue title, using the
        # visible page's extracted title only when that record has no name.
        data["purchased_name"] = titles.get(data.get("purchased_asin")) or data.get(
            "purchased_name"
        )
        detail = compute_reward_for_step(data, gt, inventory, attribute_judge=None)
        details[sid] = detail
        rewards[sid] = detail["reward"]
        outcomes[sid] = int(detail["success"])
    return {
        "scorer": "MemoryArena compute_reward_for_step --no-llm (string attribute matcher)",
        "outcomes": outcomes,
        "rewards": rewards,
        "details": details,
        "chain_success": int(all(outcomes.values())),
    }
