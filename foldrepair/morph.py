from scipy.sparse.csgraph import connected_components
import numpy as np


def core(graph, rows, anchor, h, w):
    # Erode thin bridges on the lifted surface graph. Preserve the seed by
    # tracing to the nearest surviving point along valid correspondences.
    from scipy.sparse.csgraph import dijkstra
    from scipy.sparse import diags

    a, b = np.divmod(rows, w)
    dist = dijkstra(graph, indices=int(anchor))
    strength = graph.copy()
    strength.data = (strength.data <= 1.9).astype(float)
    strength.eliminate_zeros()
    req = 4 - (a == 0).astype(int) - (b == 0) - (a == h - 1) - (b == w - 1)
    avail = np.ones(len(rows), bool)
    for radius in range(0, 7):
        if radius > 0:
            avail &= (strength @ avail.astype(float)) >= req
        here = np.argmin(np.where(avail, dist, np.inf))
        if not avail[here] or dist[here] > 12:
            break
        sub = diags(avail.astype(float)) @ strength @ diags(avail.astype(float))
        _, labels = connected_components(sub, directed=False)
        take = labels == labels[here]
        counts = np.bincount(rows[take], minlength=h * w)
        ambiguity = (counts > 1).mean()
        coverage = (counts > 0).mean()
        if coverage < 0.40:
            break
        if ambiguity > 0.02:
            continue
        # Recover parts eroded along the boundary only if they attach locally.
        for _ in range(radius + 1):
            growth = (graph @ take.astype(float)) > 0
            counts = np.bincount(rows[take], minlength=h * w)
            take |= growth & (counts[rows] == 0)
        if not take[anchor]:
            continue
        return take
    return np.isfinite(dist)
