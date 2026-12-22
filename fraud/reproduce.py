"""Re-run EDA, cross-validation and validation in a fresh folder, with a separate test step."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="A new folder name inside runs, e.g. baseline")
    parser.add_argument(
        "--final", action="store_true", help="Evaluate an existing frozen run once"
    )
    args = parser.parse_args()
    if (
        not args.name
        or args.name in (".", "..")
        or not all(ch.isalnum() or ch in "-_" for ch in args.name)
    ):
        parser.error("Use only letters, numbers, underscores and hyphens.")
    root = Path(__file__).resolve().parents[1]
    target = root / "runs" / args.name
    if args.final:
        if not (target / "models/manifest.json").is_file():
            parser.error("Run the training step before requesting a final check.")
        modules = ["evaluate"]
    else:
        if target.exists():
            parser.error(
                "Run exists. Choose a new name or inspect the existing results."
            )
        target.mkdir(parents=True)
        modules = ["explore", "train", "policy"]
    env = dict(os.environ, TRACE_RUN_DIR=str(target))
    for module in modules:
        subprocess.run(
            [sys.executable, "-m", f"fraud.{module}"], check=True, env=env, cwd=root
        )
    print("Saved run", target)


if __name__ == "__main__":
    main()
