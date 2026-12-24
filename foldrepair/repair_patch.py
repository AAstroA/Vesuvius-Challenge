# SPDX-License-Identifier: MIT
"""Command-line repair for a local, hand-selected patch on a Vesuvius mesh."""
from pathlib import Path
import json
import argparse
import numpy as np
from foldrepair.region import readmesh, block, sample, unit, expand, export_tifxyz
from foldrepair.repair import repair
from foldrepair.geometry import orientation, decide


def process(mesh, ct, pred, box, anchor, out, factor=4, offset=0, check=None):
    """Use inclusive zero-based mesh bounds and an integer seed on the input grid."""
    r0, c0, r1, c1 = box
    i, j = anchor
    if not (
        0 <= r0 <= i <= r1
        and 0 <= c0 <= j <= c1
        and r1 - r0 >= 2
        and c1 - c0 >= 2
        and factor >= 1
    ):
        raise ValueError("invalid box, anchor, or upsampling factor")
    if max(r1 - r0, c1 - c0) * factor > 200:
        raise ValueError("select a smaller patch or reduce --factor")
    meta = json.loads((mesh / "meta.json").read_text())
    scale = np.array(meta["scale"], float)
    if scale.shape != (2,) or not np.isclose(*scale) or min(scale) <= 0:
        raise ValueError("expected positive isotropic tifxyz scale")
    a = readmesh(mesh)[r0 : r1 + 1, c0 : c1 + 1].astype(float)
    if (
        a.shape != (r1 - r0 + 1, c1 - c0 + 1, 3)
        or not np.isfinite(a).all()
        or np.min(a) < 0
    ):
        raise ValueError("choose a dense box inside the mesh without missing data")
    p = expand(a, factor)
    center_r, center_c = np.array(a.shape[:2]) // 2
    v = np.cross(a[-1, center_c] - a[0, center_c], a[center_r, -1] - a[center_r, 0])
    if np.linalg.norm(v) < 1e-6:
        raise ValueError("degenerate chart")
    d = unit(v)
    orig = orientation(p, p, d)
    if orig["reversals"]:
        raise ValueError("non-monotone projection, select a smaller box")
    grid = p[:, :, None] + np.arange(-56, 57)[:, None] * d
    lo = np.floor(grid.min(axis=(0, 1, 2))[::-1]).astype(int)
    hi = np.ceil(grid.max(axis=(0, 1, 2))[::-1]).astype(int) + 1
    if np.prod(hi - lo) > 400000000:
        raise ValueError("this dense crop exceeds 400M voxels, use a smaller box")

    def read(g):
        spec = json.loads((g / ".zarray").read_text())
        if np.dtype(spec["dtype"]) != np.uint8:
            raise ValueError("expected uint8 Zarr v2 arrays")
        return sample(block(g, lo, hi), grid, lo[::-1])

    raw = read(ct)
    prob = read(pred) / 255.0
    seed = ((i - r0) * factor, (j - c0) * factor, offset)
    res = repair(raw, prob, seed)
    q = p + res.delta[..., None] * d
    verdict, rect, sub, stats = decide(p, q, d, res)
    if check is not None:
        row, col, height = check
        if not (
            int(row) == row
            and int(col) == col
            and r0 <= row <= r1
            and c0 <= col <= c1
            and np.isfinite(height)
        ):
            raise ValueError("check point outside box or invalid")
        pos = (int(row - r0) * factor, int(col - c0) * factor)
        error = float(abs(res.delta[pos] - height))
        stats["check_error"] = error
        if not res.support[pos] or error > 6:
            verdict, rect, sub = "review", None, None
            stats["reason"] = (
                "second trusted point unsupported or disagrees by more than 6 voxels"
            )
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        mesh=mesh.name,
        ct=str(ct),
        prediction=str(pred),
        box=box,
        anchor=anchor,
        offset=offset,
        direction_xyz=d.tolist(),
        factor=factor,
        status=verdict,
        export_rc=rect,
        **res.metrics,
        **stats
    )
    (out / "decision.json").write_text(json.dumps(info, indent=2) + "\n")
    np.savez_compressed(
        out / "diagnostics.npz", proposed_offset=res.delta, matched=res.support
    )
    if rect is not None:
        export_tifxyz(out / "repair.tifxyz", q[sub], float(scale[0]) * factor)
    return info


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--mesh", type=Path, required=True, help="input tifxyz folder")
    for flag in ("ct", "pred"):
        args.add_argument(
            "--" + flag,
            type=Path,
            required=True,
            help="local level-0 Zarr v2 array folder",
        )
    args.add_argument(
        "--box", nargs=4, type=int, required=True, metavar=("R0", "C0", "R1", "C1")
    )
    args.add_argument(
        "--anchor", nargs=2, type=int, required=True, metavar=("ROW", "COL")
    )
    args.add_argument("--factor", type=int, default=4)
    args.add_argument(
        "--offset",
        type=float,
        default=0,
        help="signed voxel displacement along row cross column",
    )
    args.add_argument(
        "--check",
        type=float,
        nargs=3,
        metavar=("ROW", "COL", "OFFSET"),
        help="optional second trusted point in input mesh coordinates",
    )
    args.add_argument(
        "--out", type=Path, required=True, help="new directory, never overwrite input"
    )
    print(json.dumps(process(**vars(args.parse_args())), indent=2))
