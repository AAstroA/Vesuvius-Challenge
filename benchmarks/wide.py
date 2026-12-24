"""Larger scan patches. Only download chunks intersecting the rays, plus a small halo."""

import itertools, json
import numpy as np
import numcodecs
from foldrepair.region import expand, unit
from foldrepair.fetch import paths, readmesh, CACHE
from foldrepair.fetch import cached
from concurrent.futures import ThreadPoolExecutor
import hashlib

LARGE = {"field": (139, 72, 72, 24), "field2": (1447, 160, 63, 16)}


def chart(name, factor):
    n, i, j, r = LARGE[name]
    ct, pred, m = paths(n)
    p = readmesh(CACHE / "s3" / m)[i - r : i + r + 1, j - r : j + r + 1].astype(float)
    d = unit(np.cross(p[-1, r] - p[0, r], p[r, -1] - p[r, 0]))
    return expand(p, factor), d


def coords(p, d, half):
    return p[:, :, None] + np.arange(-half, half + 1)[:, None] * d


def keys(xyz, side):
    # Include trilinear neighbors on all chunk boundaries.
    x = xyz.reshape(-1, 3)
    span = (x.min(0).astype(int) // side) * side
    mask = np.zeros(tuple(((x.max(0) - span + 2) // side + 1).astype(int)), bool)
    low = x.astype(int) - span
    high = low + 1
    for i, j, k in itertools.product([low, high], repeat=3):
        mask[i[:, 0] // side, j[:, 1] // side, k[:, 2] // side] = True
    return ["/".join(map(str, idx[::-1])) for idx in np.argwhere(mask) + span // side]


def manifest(name):
    ct, pred, m = paths(LARGE[name][0])
    p, d = chart(name, 4)
    xyz = coords(p, d, 56)
    return [g + k for g, side in ((ct, 128), (pred, 192)) for k in keys(xyz, side)]


def sample_chunks(group, xyz):
    """Trilinear interpolation via chunk buckets with no implicit fill."""
    path = CACHE / "s3" / group
    meta = json.loads((path / ".zarray").read_text())
    cs = np.array(meta["chunks"])
    codec = numcodecs.get_codec(meta["compressor"]) if meta["compressor"] else None
    dtype = np.dtype(meta["dtype"])
    x = xyz.reshape(-1, 3)[:, ::-1]
    lo = x.astype(np.int32)
    frac = (x - lo).astype(np.float32)
    out = np.zeros(len(x), np.float32)
    size = tuple((np.array(meta["shape"]) + cs - 1) // cs)
    pieces = {}
    for step in itertools.product([0, 1], repeat=3):
        point = lo + np.asarray(step, np.int32)
        weight = np.prod(np.where(step, frac, 1 - frac), axis=1)
        ix = np.ravel_multi_index((point // cs).T, size)
        order = ix.argsort(kind="stable")
        breaks = np.r_[0, np.flatnonzero(np.diff(ix[order])) + 1, len(ix)]
        for a, b in zip(breaks[:-1], breaks[1:]):
            n = ix[order[a]]
            ck = np.unravel_index(n, size)
            if n not in pieces:
                key = meta.get("dimension_separator", ".").join(map(str, ck))
                raw = (path / key).read_bytes()
                pieces[n] = np.frombuffer(
                    codec.decode(raw) if codec else raw, dtype=dtype
                ).reshape(cs)
            sub = order[a:b]
            out[sub] += weight[sub] * pieces[n][tuple((point[sub] - cs * ck).T)]
    return out.reshape(xyz.shape[:-1])


def wide_profiles(name):
    p, d = chart(name, 4)
    ct, pred, _ = paths(LARGE[name][0])
    xyz = coords(p, d, 56)
    return p, d, sample_chunks(ct, xyz), np.clip(sample_chunks(pred, xyz) / 255.0, 0, 1)


if __name__ == "__main__":
    import sys

    require = sorted(set(k for name in LARGE for k in manifest(name)))
    print(
        "chunks",
        len(require),
        "new",
        sum(not (CACHE / "s3" / k).exists() for k in require),
        "new CT",
        sum("/volumes/" in k and not (CACHE / "s3" / k).exists() for k in require),
    )
    if "--download" in sys.argv:
        with ThreadPoolExecutor(7) as ex:
            hashes = {}
            for count, (key, path) in enumerate(
                zip(require, ex.map(cached, require)), 1
            ):
                hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
                if count % 30 == 0:
                    print(count, "of", len(require), flush=True)
        (CACHE / "wide.json").write_text(json.dumps(hashes, indent=2))
