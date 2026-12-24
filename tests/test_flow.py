# SPDX-License-Identifier: MIT
"""Exhaustive numerical checks for the ordered-label solver."""

import itertools
import unittest

import numpy as np

from foldrepair.flow import solve


def _energy(labels, cost, weight, slope, anchors):
    """Score one labeling directly, independent of the graph construction."""
    if np.any((anchors >= 0) & (anchors != labels)):
        return np.inf
    value = cost[(*np.indices(labels.shape), labels)].sum()
    weights = (weight, weight) if np.isscalar(weight) else weight
    for axis, edge_weight in enumerate(weights):
        diff = np.abs(np.diff(labels, axis=axis))
        if slope is not None and np.any(diff > slope):
            return np.inf
        value += (diff * edge_weight).sum()
    return value


class FlowTests(unittest.TestCase):
    def test_brute_force(self):
        rng = np.random.default_rng(42)
        shapes = [(1, 1, 5), (1, 3, 4), (3, 1, 4), (2, 2, 5), (2, 3, 3)]
        for h, w, k in shapes:
            for slope in (None, 0, 1, 2, 10):
                for weighted in (False, True):
                    with self.subTest(shape=(h, w, k), slope=slope, weighted=weighted):
                        cost = rng.normal(size=(h, w, k)).round(4)
                        weight = (
                            (
                                rng.random((h - 1, w)).round(4),
                                rng.random((h, w - 1)).round(4),
                            )
                            if weighted
                            else 0.3
                        )
                        anchors = np.full((h, w), -1)
                        if weighted:
                            anchors[0, 0] = rng.integers(k)
                        best = min(
                            _energy(
                                np.reshape(values, (h, w)), cost, weight, slope, anchors
                            )
                            for values in itertools.product(range(k), repeat=h * w)
                        )
                        result = solve(cost, weight, slope, anchors)
                        self.assertEqual(result.shape, (h, w))
                        self.assertEqual(result.dtype, np.int32)
                        self.assertAlmostEqual(
                            _energy(result, cost, weight, slope, anchors), best
                        )

    def test_forced_ramp(self):
        # Hard slope holds in both directions, including at a zero TV weight.
        cost = np.zeros((1, 5, 5))
        for start, end in [(0, 4), (4, 0)]:
            anchors = np.array([[start, -1, -1, -1, end]])
            expected = np.linspace(start, end, 5).reshape(1, 5)
            np.testing.assert_array_equal(solve(cost, 0, 1, anchors), expected)

    def test_infeasible(self):
        for slope in (0, 1):
            with self.assertRaises(ValueError):
                solve(np.zeros((2, 2, 4)), 0, slope, np.array([[0, -1], [-1, 3]]))

    def test_single_level(self):
        out = solve(np.zeros((2, 3, 1)))
        np.testing.assert_array_equal(out, np.zeros((2, 3), dtype=np.int32))

    def test_large_finite_cost(self):
        cost = np.array([[[-1e308, 1e308], [1e308, -1e308]]])
        np.testing.assert_array_equal(solve(cost, 1e307), [[0, 1]])

    def test_reduced_scale(self):
        # Summed costs at the default scale would overflow a 32-bit flow.
        cost = np.array([[[0, 3e7, 4e7], [5e7, 4e7, 0]]])
        np.testing.assert_array_equal(solve(cost, 1e6, 1), [[1, 2]])
        np.testing.assert_array_equal(solve(cost, 1e6, None), [[0, 2]])
        np.testing.assert_array_equal(solve(cost, 1e8, None), [[2, 2]])

    def test_disconnected_tied_columns(self):
        anchors = np.array([[0, -1, 2], [-1, -1, 2]])
        labels = solve(np.zeros((2, 3, 5)), 0, 1, anchors)
        np.testing.assert_array_equal(labels[0], [0, 1, 2])
        self.assertEqual(labels[1, 2], 2)
        for axis in (0, 1):
            self.assertLessEqual(np.abs(np.diff(labels, axis=axis)).max(), 1)

    def test_invalid_inputs(self):
        cost = np.zeros((2, 2, 4))
        for bad in (np.ones((2, 4)), np.ones((1, 1, 0)), np.full_like(cost, np.nan)):
            with self.assertRaises(ValueError):
                solve(bad)
        for kwargs in (
            dict(weight=-1),
            dict(weight=np.inf),
            dict(weight=(np.zeros(1),) * 2),
            dict(anchors=np.ones((2, 2))),
            dict(anchors=np.full((2, 2), 4)),
            dict(slope=-1),
            dict(slope=1.5),
        ):
            with self.assertRaises(ValueError):
                solve(cost, **kwargs)


if __name__ == "__main__":
    unittest.main()
