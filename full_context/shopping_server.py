"""Serve the pinned WebShop FastAPI protocol with one shared catalogue/index."""

import argparse
from copy import copy, deepcopy
import os
from pathlib import Path
import random


class SessionGoals:
    """Stock SimServer.receive can mutate a selected goal; copy it at selection."""

    def __init__(self, goals):
        self.goals = goals

    def __getitem__(self, index):
        return deepcopy(self.goals[index])


def make_server():
    from env.env_systems.web_shopping_env.runtime.service import launch_lite
    from env.env_systems.web_shopping_env.runtime.service.web_agent_site.envs.web_agent_text_env import (
        SimServer,
        WebAgentTextEnv,
    )

    root = Path(os.environ["MEMORYARENA_WEBSHOP_DATA_ROOT"])
    path = os.environ.get(
        "MEMORYARENA_WEBSHOP_ITEMS_FILE", str(root / "items_shuffle.json")
    )

    class IsolatedWorlds(launch_lite.WebshopEnvServerLite):
        def __init__(self):
            super().__init__(limit_goals=-1)
            # Same product, goal and retrieval setup as run_shopping.py's -1 default.
            # Stock generate_product_prices samples when a catalogue price is a range.
            # This environment seed does not affect actor sampling.
            random.seed(20261207)
            self.prototype = SimServer(
                "http://127.0.0.1:3000", path, limit_goals=-1, human_goals=0
            )

        def create(self):
            self._max_id += 1
            env_id = self._max_id
            server = copy(self.prototype)
            server.user_sessions = {}
            server.goals = SessionGoals(self.prototype.goals)
            self.env[env_id] = WebAgentTextEnv(
                observation_mode="text",
                file_path=path,
                server=server,
                human_goals=0,
                num_products=None,
                limit_goals=-1,
            )
            self.ls.append(env_id)
            return env_id

    launch_lite.webshop_env_server_lite = IsolatedWorlds()
    return launch_lite.app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=36004)
    args = parser.parse_args()
    root = Path(os.environ["MEMORYARENA_WEBSHOP_DATA_ROOT"])
    os.environ.setdefault(
        "MEMORYARENA_WEBSHOP_ITEMS_FILE", str(root / "items_shuffle.json")
    )
    os.environ.setdefault(
        "MEMORYARENA_WEBSHOP_SEARCH_ROOT", str(root / "search_engine")
    )
    import uvicorn

    uvicorn.run(make_server(), host="127.0.0.1", port=args.port, workers=1)


if __name__ == "__main__":
    main()
