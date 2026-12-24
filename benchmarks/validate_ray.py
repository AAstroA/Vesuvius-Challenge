"""Intersections of constant XYZ rays with local triangles on a second reconstruction."""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from foldrepair.fetch import readmesh


def hit(p, d, m, radius=80.0):
    # Filter by AABB swept out by the patch and the search interval.
    x = p.reshape(-1, 3)
    bound = abs(d) * radius
    lower = x.min(0) - bound - 40
    upper = x.max(0) + bound + 40
    valid = ((m >= lower) & (m <= upper) & (m >= 0) & np.isfinite(m)).all(2)
    a, b, c, e = m[:-1, :-1], m[:-1, 1:], m[1:, :-1], m[1:, 1:]
    v, w, u, t = valid[:-1, :-1], valid[:-1, 1:], valid[1:, :-1], valid[1:, 1:]
    tri = np.concatenate(
        [
            np.stack([pt[ok] for pt in f], axis=1)
            for f, ok in [((a, b, c), v & w & u), ((e, c, b), t & u & w)]
        ]
    ).astype(float)
    out = np.full(len(x), np.nan)
    if not len(tri):
        return out.reshape(p.shape[:2])
    e0 = np.cross(d, np.eye(3)[np.argmin(abs(d))])
    e0 /= np.linalg.norm(e0)
    axes = np.stack([e0, np.cross(d, e0)], axis=1)
    proj = tri @ axes
    base = proj[:, 0]
    cen = proj.mean(1)
    rad = np.linalg.norm(proj - cen[:, None], axis=-1).max(1) + 1.0e-6
    loc = x @ axes
    cand = cKDTree(loc).query_ball_point(cen, rad)
    n = list(map(len, cand))
    if not sum(n):
        return out.reshape(p.shape[:2])
    i = np.repeat(np.arange(len(tri)), n)
    j = np.concatenate(cand).astype(int)
    a, b = (proj[:, 1] - base)[i], (proj[:, 2] - base)[i]
    delta = loc[j] - base[i]

    def det(a, b):
        return a[:, 0] * b[:, 1] - b[:, 0] * a[:, 1]

    denom = det(a, b)
    ok = abs(denom) > 1.0e-8
    denom[~ok] = 1
    s = det(delta, b) / denom
    t = det(a, delta) / denom
    ok &= (s >= -1.0e-7) & (t >= -1.0e-7) & (s + t <= 1 + 1.0e-7)
    zz = tri @ d
    dist = zz[i, 0] * (1 - s - t) + zz[i, 1] * s + zz[i, 2] * t - x[j] @ d
    ok &= abs(dist) <= radius
    idx = np.where(ok)[0]
    order = idx[np.argsort(-abs(dist[idx]))]
    out[j[order]] = dist[order]
    return out.reshape(p.shape[:2])


def heights(p, d, root="data/turns"):
    return np.stack(
        [hit(p, d, readmesh(Path(root) / f"PHerc0139_t{n:03}")) for n in range(41, 45)],
        axis=-1,
    )
