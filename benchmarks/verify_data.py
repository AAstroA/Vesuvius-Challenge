"""Verify immutable input lists recorded during the original experiments."""

import hashlib
import json
from pathlib import Path
import sys


def verify(wide):
    manifest = json.loads(Path(__file__).with_name("inputs.json").read_text())
    total = count = 0
    for name in ("pilot", "turns", "extended") if wide else ("pilot", "turns"):
        for key, digest in manifest[name].items():
            f = Path("data") / key
            if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
                raise ValueError(f"input missing or changed: {f}")
            count += 1
            total += f.stat().st_size
    print("Verified", count, "inputs,", total, "bytes.")


if __name__ == "__main__":
    verify("--wide" in sys.argv)
