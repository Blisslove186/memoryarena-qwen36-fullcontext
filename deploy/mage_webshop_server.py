"""Run the upstream WebShop app with --attrs and --log on a private loopback port."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    path = Path(os.environ["MAGE_WEBSHOP_ENV"]).resolve()
    if not (path / "build.json").is_file():
        raise SystemExit("Prepare the pinned MAGE full-catalog WebShop first")
    os.chdir(path)
    sys.path.insert(0, str(path))
    from web_agent_site import app as native

    if Path(native.__file__).resolve() != path / "web_agent_site/app.py":
        raise RuntimeError("Unexpected WebShop implementation")
    native.SHOW_ATTRS_TAB = True
    native.subreward_log_dir = Path("/study/logs/mage-webshop/subreward_log")
    native.subreward_log_dir.mkdir(parents=True, exist_ok=True)
    native.app.run(host="127.0.0.1", port=args.port, use_reloader=False, debug=False)


if __name__ == "__main__":
    main()
