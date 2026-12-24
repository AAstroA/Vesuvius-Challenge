# SPDX-License-Identifier: MIT
"""Nearest-sheet baseline for comparison with joint surface repair.

Independent implementation of Erwin Nieuwlaar's PHerc. 343 mesh snap,
following the published description in the Scrolls project:
https://github.com/Nieuwlaar/pherc343-first-letters/blob/main/mesh/README.md
https://github.com/ChaseHendrick/Scrolls/blob/main/docs/tools/snap.md

The caller supplies sampled profiles, so mesh normals, volume interpolation
and coordinate transforms are shared with the method under test.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


def _centers(sheet):
    """Choose one band per row of a binary (rays, samples) array."""
    count, width = sheet.shape
    half = width // 2
    offsets = np.full(count, np.nan)
    edges = np.diff(
        sheet.astype(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0)
    )
    ray, start = np.nonzero(edges == 1)
    stop = np.nonzero(edges == -1)[1]
    center = (start + stop - 1) * 0.5

    # Runs occur in increasing depth order. Keep the first on an exact tie.
    distance = np.abs(center - half)
    best = np.full(count, np.inf)
    np.minimum.at(best, ray, distance)
    candidates = np.flatnonzero(distance == best[ray])
    chosen = candidates[np.diff(ray[candidates], prepend=-1) != 0]
    ray, center = ray[chosen], center[chosen]
    offsets[ray] = center - half

    # A three-sample quadratic peak after [1, 2, 1] smoothing needs five
    # input samples. Preserve the band center at the limits of the search.
    mid = np.rint(center).astype(np.intp)
    ok = (mid >= 2) & (mid < width - 2)
    samples = sheet[ray[ok, None], mid[ok, None] + np.arange(-2, 3)].astype(float)
    left, peak, right = (samples[:, :-2] + 2 * samples[:, 1:-1] + samples[:, 2:]).T
    curvature = 2 * peak - left - right
    shift = np.divide(
        right - left, 2 * curvature, out=np.zeros_like(peak), where=curvature > 0
    )
    vertex = mid[ok] + shift
    keep = (curvature > 0) & (np.abs(vertex - center[ok]) <= 0.5)
    offsets[ray[ok][keep]] += 0.5 * (vertex[keep] - center[ok][keep])
    return offsets


def _blur(values):
    """Normalized Gaussian convolution leaves unsupported nodes missing."""
    seen = np.isfinite(values)
    mass = gaussian_filter(seen.astype(float), sigma=1.0)
    total = gaussian_filter(np.where(seen, values, 0.0), sigma=1.0)
    return np.divide(total, mass, out=np.full_like(total, np.nan), where=mass > 0)


def snap(profile, half=15):
    """Return (H, W) displacements in voxels along the given outward normals.

    Supply normalized recto probabilities of shape (H, W, 2*half+1), ordered
    from -half to +half. A probability of at least 0.2 marks a sheet. Missing
    evidence is filled from nearby offsets. Unsupported areas stay in place.
    """
    if (
        isinstance(half, (bool, np.bool_))
        or not isinstance(half, (int, np.integer))
        or half < 0
    ):
        raise ValueError("half must be a nonnegative integer")
    half = int(half)
    profile = np.asarray(profile)
    if (
        profile.ndim != 3
        or min(profile.shape) == 0
        or profile.shape[2] != 2 * half + 1
        or profile.dtype.kind not in "fiub"
        or not np.isfinite(profile).all()
        or profile.min() < 0
        or profile.max() > 1
    ):
        raise ValueError(
            "expected finite probabilities in [0, 1] of shape (H, W, 2*half+1)"
        )

    height, width, depth = profile.shape
    offsets = np.empty((height, width))
    # Bound temporary storage for runs and median windows on large meshes.
    step = max(1, 65536 // width)
    for row in range(0, height, step):
        block = profile[row : row + step].reshape(-1, depth)
        offsets[row : row + step] = _centers(block >= 0.2).reshape(-1, width)

    padded = np.pad(offsets, 2, constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (5, 5))
    for row in range(0, height, step):
        block = offsets[row : row + step]
        seen = np.isfinite(block)
        if seen.any():
            median = np.nanmedian(windows[row : row + step][seen], axis=(1, 2))
            block[seen] = np.where(
                np.abs(block[seen] - median) > 6, np.nan, block[seen]
            )

    filled = np.where(np.isfinite(offsets), offsets, _blur(offsets))
    return np.clip(np.nan_to_num(_blur(filled), nan=0.0), -half, half)
