"""Benchmark local repairs. External reconstructions are used for scoring only."""

from pathlib import Path
import numpy as np
from foldrepair.region import profiles, export_tifxyz, paths, CASES, CACHE, readmesh
from benchmarks.baseline import snap
from foldrepair.repair import repair, at
import json, time
import csv

SEEDS = dict(
    cross=(24, 4, 0),
    gap=(12, 24, 0),
    plain=(24, 4, 0),
    inner=(24, 4, 0),
    test=(20, 4, 0),
    bend=(4, 20, 0),
    field=(104, 60, 0),
    field2=(68, 60, 0),
)
OUT = Path("runs")
from foldrepair.geometry import decide


def summary(pred, valid, target, ref):
    err = abs(target - pred)
    winner = np.argmin(
        np.where(np.isfinite(ref), abs(ref - pred[..., None]), np.inf), axis=-1
    )
    edges = 0
    switches = 0
    for axis in (0, 1):
        m = np.diff(valid.astype(int), axis=axis) == 0
        m &= np.take(valid, range(valid.shape[axis] - 1), axis=axis)
        edges += int(m.sum())
        switches += int(((np.diff(winner, axis=axis) != 0) & m).sum())
    return dict(
        mae=float(err[valid].mean()),
        p95=float(np.percentile(err[valid], 95)),
        other_turn=float((winner[valid] != 1).mean()),
        count=int(valid.sum()),
        edges=edges,
        switches=switches,
        within5=float((err[valid] <= 5).mean()),
    )


def profile_centered(stack, shift, half):
    return at(
        stack, (stack.shape[-1] // 2 + shift)[..., None] + np.arange(-half, half + 1)
    )


def control(name, ct, m7):
    """Simulate shifts of an existing mesh over unchanged scan and m7 data."""
    y, x = np.indices(ct.shape[:2])
    x = x / (x.shape[1] - 1)
    y = y / (y.shape[0] - 1)
    out = []
    for shape, mask in [
        ("step", np.clip((x - 0.3) / 0.32, 0, 1)),
        ("island", np.clip((0.35 - np.hypot(x - 0.57, y - 0.52)) / 0.18, 0, 1)),
    ]:
        for shift in (-20, -15, 15, 20):
            bad = mask * shift
            c = profile_centered(ct, bad, 35)
            m = profile_centered(m7, bad, 35)
            res = repair(c, m, SEEDS[name])
            offsets = {
                "input": bad,
                "snap15": bad + snap(m[:, :, 20:51]),
                "snap35": bad + snap(m, 35),
                "repair": bad + (res.delta if res.status == "candidate" else 0),
            }
            for alg, d in offsets.items():
                out.append(
                    dict(
                        case=name,
                        shape=shape,
                        shift=shift,
                        method=alg,
                        decision=res.status,
                        mae=float(abs(d).mean()),
                        p95=float(np.percentile(abs(d), 95)),
                        moved_over_10=float((abs(d) > 10).mean()),
                    )
                )
    return out


def save_csv(p, rows):
    if not rows:
        return
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(name, external=True, save=True):
    if name in CASES:
        n, i, j, r = CASES[name]
        p, d, ct, m7 = profiles(name)
    else:
        from benchmarks.wide import LARGE, wide_profiles

        n, i, j, r = LARGE[name]
        p, d, ct, m7 = wide_profiles(name)
    mid = m7.shape[-1] // 2
    seed = SEEDS[name]
    start = time.monotonic()
    res = repair(ct, m7, seed)
    t = time.monotonic() - start
    q = p + res.delta[..., None] * d
    decision, rect, sub, geom = decide(p, q, d, res)
    geom["area_mm2"] = geom["area_voxels2"] * (0.00864 if n == 1447 else 0.009362) ** 2
    dirs = {
        "input": np.zeros_like(res.delta),
        "snap15": snap(m7[..., mid - 15 : mid + 16]),
        "snap56": snap(m7, mid),
    }
    # Recheck the comparison at one raw uint8 unit, in addition to normalized 0.2.
    dirs["snap_raw1"] = snap((m7[..., mid - 15 : mid + 16] >= 1 / 255).astype(float))
    dirs["transport"] = np.nan_to_num(res.transport)
    dirs["proposal"] = res.delta
    dirs["output"] = np.zeros_like(res.delta)
    chosen = np.zeros_like(res.delta, dtype=bool)
    if rect is not None:
        dirs["output"][sub] = res.delta[sub]
        chosen[sub] = True
    details = dict(
        case=name,
        scroll=n,
        center_rc=[i, j],
        anchor_rcd=seed,
        shape=p.shape[:2],
        ray=d.tolist(),
        decision=decision,
        export_rc=rect,
        retained_fraction=float(chosen.mean()),
        seconds=round(t, 4),
        **res.metrics,
        **geom
    )
    if external and n == 139:
        from benchmarks.validate_ray import heights

        ref = heights(p, d)
        # Compare turn 42 with either adjacent surface on the same scan ray.
        # Only the three previously reported defects and the wide crossing have this target.
        if name != "inner":
            valid = np.isfinite(ref[..., 1]) & np.isfinite(ref[..., 2])
            details["evaluation"] = {
                k: summary(v, valid, ref[..., 1], ref) for k, v in dirs.items()
            }
            if rect is not None:
                details["export_evaluation"] = {
                    k: summary(v, valid & chosen, ref[..., 1], ref)
                    for k, v in dirs.items()
                }
            details["ref_coverage"] = float(valid.mean())
            details["anchor_reference_offsets"] = [
                round(float(v), 3) if np.isfinite(v) else None for v in ref[seed[:2]]
            ]
        else:
            details["median_reference_offsets"] = [
                float(np.nanmedian(x)) if np.isfinite(x).any() else None
                for x in ref.transpose(2, 0, 1)
            ]
    else:
        ref = None
    if save:
        dest = OUT / name
        dest.mkdir(exist_ok=True, parents=True)
        if (dest / (name + ".tifxyz")).exists() and rect is None:
            raise RuntimeError(
                "existing mesh conflicts with current abstention, select a clean results folder"
            )
        (dest / "summary.json").write_text(
            json.dumps(details, indent=2, allow_nan=False) + "\n"
        )
        np.savez_compressed(
            dest / "profiles.npz",
            p=p,
            d=d,
            ct=ct.astype("f2"),
            prob=m7.astype("f2"),
            support=res.support,
            reference=ref if ref is not None else [],
            **dirs
        )
        meta = json.loads((CACHE / "s3" / paths(n)[2] / "meta.json").read_text())
        scale = 4 * meta["scale"][0]
        if rect is not None:
            export_tifxyz(dest / (name + ".tifxyz"), q[sub], scale)
            assert np.array_equal(
                readmesh(dest / (name + ".tifxyz")), q[sub].astype("f4")
            )
    return details, ct, m7


if __name__ == "__main__":
    import sys

    OUT.mkdir(exist_ok=True)
    for name in sys.argv[1:] or CASES:
        record, ct, m7 = run(name)
        print(
            name,
            record["decision"],
            record.get("export_rc"),
            record["seconds"],
            flush=True,
        )
        if name in ("plain", "inner"):
            rows = control(name, ct, m7)
            save_csv(OUT / name / "controlled.csv", rows)
