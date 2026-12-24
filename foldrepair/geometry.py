# SPDX-License-Identifier: MIT
"""Mesh diagnostics for parallel-ray charts."""
import numpy as np


def orientation(p, q, d):
    def normals(x):
        return np.concatenate(
            [
                np.cross(x[1:, :-1] - x[:-1, :-1], x[:-1, 1:] - x[:-1, :-1]),
                np.cross(x[:-1, 1:] - x[1:, 1:], x[1:, :-1] - x[1:, 1:]),
            ]
        )

    a, b = normals(p), normals(q)
    ra, rb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    return dict(
        reversals=int(((a @ d <= 0) | (b @ d <= 0)).sum()),
        wrong_normal=int(((a * b).sum(-1) <= 0).sum()),
        area_ratio=float(rb.sum() / ra.sum()),
        area_voxels2=float(0.5 * rb.sum()),
        area_p99=float(np.percentile(rb / np.maximum(ra, 0.0001), 99)),
    )


def partial(res):
    """Largest supported rectangle containing the seed. Return inclusive bounds."""
    from scipy.ndimage import distance_transform_edt

    if (
        res.status != "review"
        or res.metrics["ambiguous"] > 0.05
        or res.metrics["supported"] < 0.60
    ):
        return None
    h, w = res.delta.shape
    i, j, _ = res.seed
    ok = distance_transform_edt(~res.support) <= 1.5
    for axis in (0, 1):
        hard = np.abs(np.diff(res.delta, axis=axis)) > 5
        sl = np.swapaxes(ok, axis, 0)
        sl[:-1] &= ~np.swapaxes(hard, axis, 0)
        sl[1:] &= ~np.swapaxes(hard, axis, 0)
    if not ok[i, j]:
        return None
    left = np.max(np.where(ok[:, : j + 1], -1, np.arange(j + 1)), axis=1) + 1
    right = np.min(np.where(ok[:, j:], w, np.arange(j, w)), axis=1) - 1
    best, box = 0, None
    for start in range(i, -1, -1):
        ll = np.maximum.accumulate(left[start:])
        rr = np.minimum.accumulate(right[start:])
        height = np.arange(1, h - start + 1)
        size = height * (rr - ll + 1)
        size[(height < 8) | (rr - ll + 1 < 8) | (height <= i - start)] = 0
        t = np.argmax(size)
        if size[t] > best:
            best = size[t]
            box = (int(start), int(ll[t]), int(start + t), int(rr[t]))
    if box is None or best < 0.25 * h * w:
        return None
    a, b, c, e = box
    if np.mean(abs(res.delta[a : c + 1, b : e + 1]) > 11) < 0.02:
        return None
    return box


def decide(p, q, d, res):
    """Choose one rectangular patch or abstain. No reference mesh used."""
    geom = orientation(p, q, d)
    if geom["reversals"] or geom["wrong_normal"]:
        res.status = "review"
    rect = (
        (0, 0, p.shape[0] - 1, p.shape[1] - 1)
        if res.status == "candidate"
        else partial(res)
    )
    if rect is None:
        return res.status, None, None, geom
    a, b, c, e = rect
    mask = np.s_[a : c + 1, b : e + 1]
    sub = orientation(p[mask], q[mask], d)
    if sub["reversals"] or sub["wrong_normal"]:
        return "review", None, None, geom
    return ("candidate" if res.status == "candidate" else "partial"), rect, mask, sub
