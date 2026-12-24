"""Run from the project directory. Add --fetch once to download public data."""

import argparse
from subprocess import run
from pathlib import Path
import sys
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wide", action="store_true", help="include the two larger spatial windows"
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="download missing inputs before verification",
    )
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)

    def step(*parts):
        run([sys.executable, "-u", *parts], check=True)

    step("-m", "unittest", "discover", "-v")
    if args.fetch:
        step("-m", "foldrepair.fetch")
        step("-m", "benchmarks.fetch_turns")
        if args.wide:
            step("-m", "benchmarks.wide", "--download")
    step("-m", "benchmarks.verify_data", *(["--wide"] if args.wide else []))
    step(
        "-m",
        "benchmarks.trials",
        "cross",
        "test",
        "bend",
        "plain",
        "inner",
        "gap",
        *(["field", "field2"] if args.wide else [])
    )
    step("-m", "benchmarks.sensitivity")
    step("-m", "benchmarks.check_guard")
    step("-m", "benchmarks.figures", *(["--wide"] if args.wide else []))
    step("-m", "benchmarks.inspect_ct")
    step("-m", "benchmarks.record")
    print("Finished. Open runs/inspect.html for the CT comparison.")


if __name__ == "__main__":
    main()
