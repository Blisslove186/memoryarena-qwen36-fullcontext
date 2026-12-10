"""CPU-only positive and negative purchase controls using the pinned MAGE client and server."""

import json
import os
from pathlib import Path
import sys
import uuid


def probe(study):
    sys.path.insert(0, str(Path(os.environ["MAGE_ROOT"]) / "benchmark/webshop"))
    from webshop_env import Webshop

    manifest = json.loads((study / "protocol/manifest.json").read_bytes())
    tid = manifest["domains"]["shopping"]["smoke"][0]
    tasks = study / "assets/tasks/bundled_shopping/data.jsonl"
    with tasks.open(encoding="utf8") as f:
        row = next(r for r in map(json.loads, f) if str(r["id"]) == tid)
    target = row["answers"][0]["target_asin"]
    env = Webshop(web_url=os.environ["MAGE_WEBSHOP_URL"])
    good, wrong = (f"bundle_{tid}_0_w{uuid.uuid4().hex[:8]}" for _ in range(2))
    for session in [good, wrong]:
        initial, _, _, _, grounded = env.step(session, "reset[]")
        if not grounded or "[Search]" not in initial:
            raise RuntimeError("Pinned WebShop did not start a valid bundle session")
    # Actual catalogue search, product click and purchase with a different ASIN.
    env.step(wrong, "search[shampoo]")
    alternatives = [
        asin for asin in env.sessions[wrong].get("asins", []) if asin != target
    ]
    if not alternatives:
        raise RuntimeError("Expected real catalogue alternatives")
    env.step(wrong, f"click[{alternatives[0]}]")
    _, reward0, done0, _, ground0 = env.step(wrong, "click[Buy Now]")
    if (
        not done0
        or not ground0
        or reward0 != 0
        or env.sessions[wrong].get("reward") != 0
        or env.sessions[wrong].get("asin") != alternatives[0]
        or env.sessions[good].get("asin")
    ):
        raise RuntimeError("Incorrect nonmatching purchase or shared session state")
    # CPU control only: navigate directly to the known target through the same native
    # HTML item and checkout endpoints. This reward check does not assume its title ranks first.
    page, _ = env.webshop_text(
        session=good, page_type="item", asin=target, query_string="product", page_num=1
    )
    if "[Buy Now]" not in page:
        raise RuntimeError("Expected the real product page")
    _, receipt = env.webshop_text(session=good, page_type="end", asin=target)
    if receipt.get("reward") != 1:
        raise RuntimeError("Matching-ASIN checkout did not receive native reward 1")
    return {
        "protocol": "mage-webshop-full-context-v2",
        "chain": tid,
        "subtask_index": 0,
        "matching_asin": target,
        "nonmatching_asin": alternatives[0],
        "search_result_count": len(alternatives),
        "separate_sessions": True,
        "matching_via_native_product_and_checkout_urls": True,
        "scorer_controls": {"matching": receipt["reward"], "nonmatching": reward0},
    }


if __name__ == "__main__":
    root = Path("/study")
    result = probe(root)
    target = root / "protocol/mage-webshop-control.json"
    temp = target.with_suffix(".pending")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(target)
