"""Read local level-0 patches. XYZ coordinates in voxels. Arrays stored ZYX."""

import json
from pathlib import Path
import itertools
import numpy as np
from scipy import ndimage as ndi
import numcodecs
import tifffile
from foldrepair.fetch import CACHE, CASES, paths, readmesh


def block(path, lo, hi):
    """Read an unsharded Vesuvius Zarr v2 region without loading other chunks."""
    meta = json.loads((path / ".zarray").read_text())
    cs = np.array(meta["chunks"])
    codec = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
    dtype = np.dtype(meta["dtype"])
    out = np.empty(tuple(hi - lo), dtype)
    if (
        meta["order"] != "C"
        or meta["filters"]
        or np.any(lo < 0)
        or np.any(hi > meta["shape"])
    ):
        raise ValueError("unsupported Zarr or out of bounds")
    for idx in itertools.product(
        *(range(l, h + 1) for l, h in zip(lo // cs, (hi - 1) // cs))
    ):
        key = meta.get("dimension_separator", ".").join(map(str, idx))
        raw = (path / key).read_bytes()
        piece = np.frombuffer(codec.decode(raw) if codec else raw, dtype=dtype).reshape(
            cs
        )
        start = cs * idx
        l = np.maximum(start, lo)
        h = np.minimum(start + cs, hi)
        out[tuple(map(slice, l - lo, h - lo))] = piece[
            tuple(map(slice, l - start, h - start))
        ]
    return out


def unit(d):
    return d / np.linalg.norm(d)


def expand(mesh, factor):
    r, c = (
        np.indices(((mesh.shape[0] - 1) * factor + 1, (mesh.shape[1] - 1) * factor + 1))
        / factor
    )
    return np.stack(
        [
            ndi.map_coordinates(a, [r, c], order=3, mode="nearest")
            for a in mesh.transpose(2, 0, 1)
        ],
        -1,
    )


def read_case(case, factor=4):
    n, i, j, r = CASES[case]
    ct, pred, mesh = map(lambda k: CACHE / "s3" / k, paths(n))
    p = readmesh(mesh)[i - r : i + r + 1, j - r : j + r + 1].astype(float)
    if not (p >= 0).all():
        raise ValueError("patch contains missing points")
    d = unit(np.cross(p[-1, r] - p[0, r], p[r, -1] - p[r, 0]))
    pad = abs(d) * 62 + 4
    lo = np.floor((p.min(axis=(0, 1)) - pad)[::-1]).astype(int)
    hi = np.ceil((p.max(axis=(0, 1)) + pad)[::-1]).astype(int) + 1
    return expand(p, factor), d, block(ct, lo, hi), block(pred, lo, hi), lo[::-1]


def sample(vol, xyz, origin):
    coords = np.moveaxis((xyz - origin)[..., ::-1], -1, 0)
    if np.any(coords < 0) or np.any(
        coords.reshape(3, -1).max(1) > np.array(vol.shape) - 1
    ):
        raise ValueError("attempted to sample outside downloaded region")
    return ndi.map_coordinates(vol, coords, output=np.float32, order=1, prefilter=False)


def profiles(case, factor=4, half=56):
    p, d, ct, pred, origin = read_case(case, factor)
    cols = p[:, :, None] + np.arange(-half, half + 1)[:, None] * d
    return p, d, sample(ct, cols, origin), sample(pred, cols, origin) / 255


def export_tifxyz(output, points, scale):
    output = Path(output)
    if not np.isfinite(points).all() or np.min(points) < 0:
        raise ValueError("invalid mesh")
    points = points.astype(np.float32)
    output.mkdir(exist_ok=True, parents=True)
    for k, data in zip("xyz", points.transpose(2, 0, 1)):
        tifffile.imwrite(
            output / (k + ".tif"),
            np.ascontiguousarray(data),
            photometric="minisblack",
            metadata=None,
        )
    box = [points.min(axis=(0, 1)).tolist(), points.max(axis=(0, 1)).tolist()]
    (output / "meta.json").write_text(
        json.dumps(
            dict(
                bbox=box,
                format="tifxyz",
                type="seg",
                scale=[scale, scale],
                uuid=output.name,
            ),
            indent=2,
        )
        + "\n"
    )
