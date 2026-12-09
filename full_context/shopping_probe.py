"""Live CPU control: two independent carts, real search/page/click/checkout, offline scoring."""

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import re
from types import SimpleNamespace


def check(directory):
    from env.env_systems.web_shopping_env.runtime.controller.types import ActionFormat
    from env.env_systems.web_shopping_env.runtime.reward_helpers import CatalogLookup
    from env.env_systems.web_shopping_env.compute_reward import compute_reward_for_step
    from .adapters.shopping import make_client, _rows, score
    from .traces import atomic

    directory.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ["MEMORYARENA_WEBSHOP_DATA_ROOT"])
    task = {
        "task_id": "private-engineering-check",
        "task_description": "CPU checkout validation",
        "agent_instruction": "Find and buy a bottle of shampoo.",
        "steps": [{"step": 1}],
        "global_constraints": {},
        "target_products": [],
    }
    task_path = directory / "cpu-probe-task.json"
    atomic(task_path, task)

    def client():
        return make_client(
            env_server_base=os.environ["MEMORYARENA_SHOP_URL"],
            data_len=1,
            task_file=str(task_path),
            action_format=ActionFormat.REACT,
            timeout=900,
            max_rounds=60,
            enable_feedback=False,
            product_catalog_dir=str(data_root / "product_catalog"),
            domain_data_path=str(data_root / "domain_data.json"),
        )

    with ExitStack() as stack:
        a = stack.enter_context(closing(client()))
        b = stack.enter_context(closing(client()))
        a.reset(0)
        b.reset(0)
        initial = b.observe()
        result = a.step("search[shampoo]")
        actions = a._get("available_actions")["clickables"]
        asin = next(x for x in actions if re.fullmatch(r"[a-z0-9]{10}", x))
        page = a.step(f"click[{asin}]")
        receipt = a.step("click[Buy Now]")
        if (
            not receipt.done
            or str(a.last_purchased_asin).lower() != asin
            or "Your score" in receipt.state
        ):
            raise ValueError(
                "Live shopping receipt did not report clicked product without grading content"
            )
        if a.env_id == b.env_id or b.observe() != initial or b.purchased_asins:
            raise ValueError("Independent shopping sessions changed each other's state")
        # Construct positive and negative control labels for the same actual submission.
        # These synthetic labels are only used here, never to evaluate a benchmark sample.
        bought = dict(
            step=1,
            purchased_asin=a.last_purchased_asin,
            purchased_price=a.last_purchased_price,
        )
        scores = {}
        for label, target in [
            ("matching", asin),
            ("incompatible", "synthetic-control"),
        ]:
            gold = {
                "target_asin": target,
                "requirements": {"attributes": ["impossible-synthetic-control"]},
            }
            scores[label] = compute_reward_for_step(
                bought, gold, CatalogLookup({}, {})
            )["success"]
        if scores != {"matching": True, "incompatible": False}:
            raise ValueError(f"Failed positive/negative purchase test: {scores}")
        atomic(
            directory / "shopping-live-control.json",
            {
                "check": "MemoryArena live private-service checkout; no LLM or benchmark tasks",
                "visible_search_observation": result.state,
                "visible_product_page": page.state,
                "visible_receipt": receipt.state,
                "purchased_asin": a.last_purchased_asin,
                "independent_session_observation": initial,
                "scorer_controls": scores,
            },
        )
    # Exercise full official scoring IO (including the 1.18M-item title store)
    # with programmed submissions on a smoke-only ID. Never reuse as a rollout.
    manifest = (
        json.loads((directory / "manifest.json").read_bytes())
        if (directory / "manifest.json").exists()
        else None
    )
    chain_id = (
        manifest["domains"]["shopping"]["smoke"][0] if manifest else next(iter(_rows()))
    )
    row = _rows()[chain_id]
    submissions = {
        str(i): {"purchased_asin": None} for i in range(1, len(row["answers"]) + 1)
    }
    submissions["1"] = {
        "purchased_asin": row["answers"][0]["target_asin"],
        "purchased_price": 10.0,
    }
    graded = score(
        SimpleNamespace(directory=directory, forced_zero=set()), chain_id, submissions
    )
    if graded["outcomes"] != {sid: int(sid == "1") for sid in submissions}:
        raise ValueError(
            "Failed official scoring of deliberate matching/nonpurchase inputs"
        )
    atomic(
        directory / "shopping-native-control.json",
        {
            "purpose": "CPU-only programmed score controls; excluded from benchmark metrics",
            "chain_id": chain_id,
            "submissions": submissions,
            "native": graded,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", required=True, type=Path)
    check(parser.parse_args().directory)
