# SPDX-License-Identifier: MIT
"""Numerical checks for the nearest-sheet comparison."""

import unittest

import numpy as np
from scipy.ndimage import gaussian_filter

from benchmarks.baseline import snap


class SnapTests(unittest.TestCase):
    def test_nearest_center_and_tie(self):
        p = np.zeros((2, 3, 31))
        p[..., 8:14] = 1.0  # -4.5, nearer edge but more distant center
        p[..., 18] = 0.2  # +3
        p[..., 15] = 0.199
        np.testing.assert_allclose(snap(p), 3)
        p[..., 8:14] = 0
        p[..., 12] = 0.2  # -3, first of the equally near bands
        np.testing.assert_allclose(snap(p), -3)

    def test_band_width_and_limits(self):
        for start, end in [(0, 0), (1, 2), (3, 4), (3, 8), (0, 10), (10, 10)]:
            p = np.zeros((1, 1, 11), dtype=np.float32)
            p[..., start : end + 1] = 1
            np.testing.assert_allclose(snap(p, 5), (start + end) / 2 - 5)
        np.testing.assert_array_equal(snap(np.ones((1, 2, 1)), 0), [[0, 0]])

    def test_subvoxel_peak(self):
        p = np.zeros((1, 1, 9))
        p[..., [4, 6]] = 1
        # Smoothed values [1, 2, 2] put the quadratic vertex at +0.5.
        np.testing.assert_allclose(snap(p, 4), 0.25)
        np.testing.assert_allclose(snap(p[..., ::-1], 4), -0.25)

    def test_missing_and_outlier(self):
        p = np.zeros((13, 9, 31), dtype=np.float32)
        p[..., 13] = 0.8
        p[2:4, 3:6] = 0
        p[8, 3, [13, 26]] = [0, 1]
        original = p.copy()
        answer = snap(p)
        self.assertEqual(answer.shape, p.shape[:2])
        self.assertEqual(answer.dtype.kind, "f")
        np.testing.assert_allclose(answer, -2)
        np.testing.assert_array_equal(p, original)

    def test_exact_jump_limit_survives(self):
        raw = np.zeros((13, 13))
        raw[6, 6] = 6
        p = np.zeros((*raw.shape, 31))
        p[..., 15] = 1
        p[6, 6, [15, 21]] = [0, 1]
        np.testing.assert_allclose(snap(p), gaussian_filter(raw, 1.0))

    def test_unsupported_stays_put(self):
        p = np.zeros((19, 19, 31))
        np.testing.assert_array_equal(snap(p), np.zeros(p.shape[:2]))
        p[0, 0, 19] = 1
        answer = snap(p)
        self.assertEqual(answer[0, 0], 4)
        self.assertEqual(answer[-1, -1], 0)
        self.assertTrue(np.isfinite(answer).all())

    def test_invalid_inputs(self):
        for p in (
            np.ones((2, 3)),
            np.empty((0, 3, 31)),
            np.ones((3, 3, 30)),
            *(np.full((2, 2, 31), x) for x in (np.nan, np.inf, -1, 1.1)),
        ):
            with self.assertRaises(ValueError):
                snap(p)
        for half in (True, -3, 3.5):
            with self.assertRaises(ValueError):
                snap(np.ones((1, 1, 31)), half)


if __name__ == "__main__":
    unittest.main()
