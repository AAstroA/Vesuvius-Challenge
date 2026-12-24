# SPDX-License-Identifier: MIT
"""Ordered-label TV minimization on a four-neighbor grid.

The layered construction follows H. Ishikawa, "Exact optimization for Markov
random fields with convex priors", IEEE TPAMI 25(10), 2003,
https://doi.org/10.1109/TPAMI.2003.1233908.

SciPy's maximum_flow uses integer capacities. This solver exactly minimizes
the quantized energy, normally using 10,000 units per cost unit. It requires
only NumPy and SciPy.
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow


def _weights(weight, height, width):
    shapes = ((height - 1, width), (height, width - 1))
    if np.isscalar(weight) or (isinstance(weight, np.ndarray) and weight.ndim == 0):
        if not np.isfinite(weight) or weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        return tuple(np.full(shape, weight, dtype=np.float64) for shape in shapes)

    vertical, horizontal = weight
    pair = tuple(np.asarray(w, dtype=np.float64) for w in (vertical, horizontal))
    for w, shape in zip(pair, shapes):
        if w.shape != shape or not np.isfinite(w).all() or np.any(w < 0):
            raise ValueError(
                f"expected finite nonnegative edge weights of shape {shape}"
            )
    return pair


def solve(cost, weight=0.15, slope=3, anchors=None):
    """Return the int32 (H, W) minimizer for the quantized costs.

    Minimize sum_p cost[p, label[p]] + sum_pq weight[pq] * |label[p]-label[q]|.
    The unary array has shape (H, W, K) and finite entries. Use a scalar weight
    or a pair of nonnegative vertical (H-1, W) and horizontal (H, W-1) arrays.
    Neighbor differences cannot exceed slope in either direction, even on
    zero-weight edges. Pass None for no bound. Anchors are an integer (H, W)
    array with -1 for free pixels and 0 through K-1 for fixed labels.
    Incompatible anchors and slope raise ValueError.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 3 or min(cost.shape) == 0 or not np.isfinite(cost).all():
        raise ValueError("cost must be a nonempty finite (H, W, K) array")
    h, w, k = cost.shape
    weights = _weights(weight, h, w)
    if slope is not None:
        if not isinstance(slope, (int, np.integer)) or slope < 0:
            raise ValueError("slope must be a nonnegative integer or None")
        slope = int(slope)
    if anchors is None:
        anchors = np.full((h, w), -1, dtype=np.int32)
    else:
        anchors = np.asarray(anchors)
        if (
            anchors.shape != (h, w)
            or anchors.dtype.kind not in "iu"
            or np.any(anchors < -1)
            or np.any(anchors >= k)
        ):
            raise ValueError("anchors must be an integer (H, W) array in [-1, K-1]")
    fixed = anchors >= 0

    # A common power-of-two scale keeps capacity sums finite for extreme data.
    largest = max(np.abs(cost).max(), *(a.max(initial=0.0) for a in weights))
    if largest > 1e100:
        scale = np.ldexp(1.0, -int(np.frexp(largest)[1]))
        cost = cost * scale
        weights = tuple(a * scale for a in weights)

    if k == 1 or slope == 0:
        labels = anchors[fixed]
        if labels.size and labels.min() != labels.max():
            raise ValueError("anchors are infeasible for the requested slope")
        label = labels[0] if labels.size else cost.sum(axis=(0, 1)).argmin()
        return np.full((h, w), label, dtype=np.int32)

    levels = k - 1
    offset = levels if slope is None else min(slope, levels)
    # Subtract a constant from each unary column. At a fixed pixel the only
    # allowed label costs zero, so no finite unary cost is needed there.
    shifted = cost - cost.min(axis=2, keepdims=True)
    shifted[fixed] = 0

    # Every feasible cut crosses exactly one unary edge per column and at
    # most offset TV links per grid edge. Use that upper bound to choose an
    # integer scale, reserving room for both rounding and reverse residuals.
    bound = shifted.max(axis=2).sum() + offset * sum(a.sum() for a in weights)
    budget = np.iinfo(np.int32).max // 2 - 1
    allowance = h * w + offset * sum(a.size for a in weights)
    if allowance >= budget:
        raise ValueError("grid too large for 32-bit flow capacities")
    scale = min(1e4, (budget - allowance) / max(1.0, bound))
    unary = np.rint(shifted * scale).astype(np.int32)
    weights = tuple(np.rint(a * scale).astype(np.int32) for a in weights)
    hard = (
        1 + int(unary.max(axis=2).sum()) + offset * sum(int(a.sum()) for a in weights)
    )
    unary[fixed] = np.where(np.arange(k) == anchors[fixed, None], 0, hard)

    # A threshold node (p, t) is on the source side iff label[p] > t.
    # Hard reverse edges force a prefix. A path from source to sink along
    # the column therefore cuts precisely the unary for the chosen label.
    nodes = np.arange(h * w * levels, dtype=np.int32).reshape(h, w, levels)
    source, sink = nodes.size, nodes.size + 1
    rows, cols, caps = [], [], []

    def add(a, b, capacity):
        a, b, capacity = np.broadcast_arrays(a, b, capacity)
        rows.append(np.asarray(a, dtype=np.int32).ravel())
        cols.append(np.asarray(b, dtype=np.int32).ravel())
        caps.append(np.asarray(capacity, dtype=np.int32).ravel())

    add(source, nodes[..., 0], unary[..., 0])
    add(nodes[..., :-1], nodes[..., 1:], unary[..., 1:-1])
    add(nodes[..., -1], sink, unary[..., -1])
    add(nodes[..., 1:], nodes[..., :-1], hard)

    # A unit of height difference incurs exactly one TV edge. The shifted
    # implications prevent height differences larger than the allowed slope.
    for a, b, edge_weight in (
        (nodes[:-1], nodes[1:], weights[0]),
        (nodes[:, :-1], nodes[:, 1:], weights[1]),
    ):
        if edge_weight.any():
            add(a, b, edge_weight[..., None])
            add(b, a, edge_weight[..., None])
        if offset < levels:
            add(a[..., offset:], b[..., :-offset], hard)
            add(b[..., offset:], a[..., :-offset], hard)

    graph = csr_matrix(
        (np.concatenate(caps), (np.concatenate(rows), np.concatenate(cols))),
        shape=(sink + 1, sink + 1),
    )
    del rows, cols, caps
    graph.eliminate_zeros()
    result = maximum_flow(graph, source, sink)
    if result.flow_value >= hard:
        raise ValueError("anchors are infeasible for the requested slope")
    residual = graph - result.flow
    residual.eliminate_zeros()
    reached = breadth_first_order(
        residual, source, directed=True, return_predecessors=False
    )
    on_source = np.zeros(sink + 1, dtype=bool)
    on_source[reached] = True
    return on_source[nodes].sum(axis=2, dtype=np.int32)
