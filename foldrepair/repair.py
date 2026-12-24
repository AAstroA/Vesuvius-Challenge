# SPDX-License-Identifier: MIT
"""One-anchor local repair on parallel scan rays. No training or ink input."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from foldrepair.flow import solve
from foldrepair.morph import core


@dataclass
class Proposal:
    delta: np.ndarray
    support: np.ndarray
    seed: tuple
    metrics: dict
    status: str
    transport: np.ndarray


def peaks(prob):
    """One ridge per continuous above-threshold band. Return floating depth."""
    h, w, k = prob.shape
    x = prob.reshape(-1, k)
    b = np.diff((x >= 0.2).astype(np.int8), axis=1, prepend=0, append=0)
    rows, starts = np.nonzero(b == 1)
    ends = np.nonzero(b == -1)[1]
    center = 0.5 * (starts + ends - 1)
    good = (starts > 0) & (ends < k) & (ends - starts <= 10)
    return rows[good], center[good]


def transport(prob, seed, cap=6):
    """Follow reciprocal nearest ridge matches over four-connected neighbors.

    Cross ambiguous edges only when the correspondence is reciprocal. The
    connected paths move in depth with the material. Incorrect jumps in the
    input mesh are therefore absorbed by the change of coordinates.
    """
    h, w, k = prob.shape
    rows, depth = peaks(prob)
    ids = np.arange(len(depth))
    a, b = np.divmod(rows, w)
    idx = np.flatnonzero((a == seed[0]) & (b == seed[1]))
    if not len(idx):
        raise ValueError("no surface near the anchor, move it onto a visible sheet")
    anchor = idx[np.argmin(abs(depth[idx] - seed[2]))]
    if abs(depth[anchor] - seed[2]) > 6:
        raise ValueError("anchor is over six voxels from any ridge")
    # Nearest match is either side of the insertion position in sorted depths.
    order = rows * (k * 2) + depth

    def nearest(off):
        query = order + off * (k * 2)
        r = np.clip(np.searchsorted(order, query), 1, len(order) - 1)
        return np.where(abs(order[r] - query) < abs(order[r - 1] - query), r, r - 1)

    rr = []
    cc = []
    cost = []
    for step in (1, w):
        to = nearest(step)
        back = nearest(-step)
        diff = abs(depth[to] - depth)
        take = (rows[to] == rows + step) & (back[to] == ids) & (diff <= cap)
        if step == 1:
            take &= b != w - 1
        rr.extend([ids[take], to[take]])
        cc.extend([to[take], ids[take]])
        cost.extend([1 + 0.1 * diff[take] ** 2] * 2)
    graph = coo_matrix(
        (np.concatenate(cost), (np.concatenate(rr), np.concatenate(cc))),
        shape=(len(ids), len(ids)),
    ).tocsr()
    dist = dijkstra(graph, indices=int(anchor))
    if np.bincount(rows[np.isfinite(dist)]).max() > 1:
        dist[~core(graph, rows, anchor, h, w)] = np.inf
    chosen = np.full(h * w, np.inf)
    np.minimum.at(chosen, rows, dist)
    valid = np.isfinite(dist)
    take = valid & (dist == chosen[rows])
    tracked = np.full(h * w, np.nan)
    tracked[rows[take]] = depth[take]
    # If multiple ridges per column are reachable, identity may be ambiguous.
    mult = np.bincount(rows[valid], minlength=h * w) > 1
    return tracked.reshape(h, w), mult.reshape(h, w)


def at(vol, pos):
    r, c = np.indices(pos.shape[:2])
    if pos.ndim == 3:
        r, c = np.broadcast_arrays(r[..., None], c[..., None], pos)[:2]
    return ndi.map_coordinates(
        vol, [r, c, pos], order=1, mode="nearest", prefilter=False
    )


def repair(ct, prob, seed, *, force=False):
    """Repair a trace from CT intensities and m7 profiles with a seed (row,col,offset).

    Depth index K//2 denotes the current input. A status of 'review' must
    never be automatically applied. A 'keep' status leaves the original intact.
    """
    ct = np.asarray(ct, float)
    prob = np.asarray(prob, float)
    if (
        ct.ndim != 3
        or ct.shape != prob.shape
        or ct.shape[2] % 2 != 1
        or ct.shape[2] < 33
        or not np.isfinite(ct).all()
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
    ):
        raise ValueError(
            "expected aligned finite H x W x (2r+1) CT and probability arrays"
        )
    h, w, k = prob.shape
    if min(h, w) < 2:
        raise ValueError("at least two rows and columns required")
    if not (0 <= seed[0] < h and 0 <= seed[1] < w and abs(seed[2]) <= k // 2):
        raise ValueError("bad anchor")
    mid = k // 2
    arg = (int(seed[0]), int(seed[1]), mid + seed[2])
    t, ambiguous = transport(prob, arg)
    seen = np.isfinite(t)
    nearest = ndi.distance_transform_edt(
        ~seen, return_distances=False, return_indices=True
    )
    ref = t[tuple(nearest)]
    ref = ndi.gaussian_filter(ref, 0.95, mode="nearest")
    radius = 8
    pos = ref[..., None] + np.arange(-radius, radius + 1)
    # Anchor-guided change of coordinates leaves only a small residual for
    # a global ordered min-cut. CT contributes independently of m7.
    m7 = ndi.gaussian_filter1d(prob, 1.05, axis=-1)
    low, high = np.percentile(ct, [15, 85])
    gray = np.clip((ct - low) / max(1.0, high - low), 0, 1)
    tissue = ndi.gaussian_filter1d(gray, 1.3, axis=-1)
    ridge = at(m7, pos)
    density = at(tissue, pos - 1.0)
    residual = np.arange(-radius, radius + 1)
    cost = -1.5 * ridge - 0.38 * density + 0.015 * abs(residual)
    cost += np.where(
        seen[..., None], 0.04 * np.minimum(abs(pos - np.nan_to_num(t)[..., None]), 6), 0
    )
    pins = np.full((h, w), -1, dtype=np.int32)
    pins[arg[:2]] = int(
        np.clip(np.round(t[arg[:2]] - ref[arg[:2]]) + radius, 0, 2 * radius)
    )
    labels = solve(cost, weight=0.095, slope=3, anchors=pins)
    field = ref + labels - radius
    field = ndi.gaussian_filter(field, 0.53, mode="nearest")
    delta = field - mid
    supported = (at(m7, field) > 0.25) & seen & ~ambiguous
    jump = np.maximum(
        np.abs(np.diff(delta, axis=0)).max(), np.abs(np.diff(delta, axis=1)).max()
    )
    metrics = {
        "tracked": float(seen.mean()),
        "ambiguous": float(ambiguous.mean()),
        "supported": float(supported.mean()),
        "max_edge_change": float(jump),
        "large_correction": float((abs(delta) > 11).mean()),
    }
    if (
        seen.mean() < 0.85
        or ambiguous.mean() > 0.05
        or supported.mean() < 0.78
        or jump > 7
    ):
        status = "review"
    elif metrics["large_correction"] < 0.02 and not force:
        status = "keep"
        delta = np.zeros_like(delta)
    else:
        status = "candidate"
    return Proposal(delta, supported, seed, metrics, status, t - mid)
