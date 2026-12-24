"""Measure sensitivity to a small change in the human seed or a deliberately wrong seed."""

from foldrepair.region import profiles
from foldrepair.repair import repair
from benchmarks.trials import summary, OUT, save_csv, SEEDS
from foldrepair.geometry import decide
import numpy as np


def examine(name):
    p, d, ct, m = profiles(name)
    ref = np.load(OUT / name / "profiles.npz")["reference"]
    valid = np.isfinite(ref[..., 1:3]).all(-1)
    y, x, z = SEEDS[name]
    rows = []
    for a, b in [(y + i, x + j) for i in [-4, 0, 4] for j in [-4, 0, 4]] + [
        (y, len(p) - 1 - x)
    ]:
        rec = dict(
            name=name, row=a, col=b, group="opposite" if b > len(p) // 2 else "near"
        )
        try:
            res = repair(ct, m, (a, b, 0))
        except ValueError:
            rows.append(dict(**rec, decision="unavailable", mae=None, other_turn=None))
            continue
        decision, _, _, _ = decide(p, p + d * res.delta[..., None], d, res)
        s = summary(res.delta, valid, ref[..., 1], ref)
        rows.append(
            dict(
                **rec,
                decision=decision,
                mae=round(s["mae"], 4),
                other_turn=round(s["other_turn"], 4)
            )
        )
    return rows


if __name__ == "__main__":
    rows = examine("cross") + examine("test")
    save_csv(OUT / "sensitivity.csv", rows)
    print((OUT / "sensitivity.csv").read_text())
