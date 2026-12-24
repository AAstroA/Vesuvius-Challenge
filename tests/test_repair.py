"""Small deterministic tests independent of all downloaded scan files."""

import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from foldrepair.region import export_tifxyz, readmesh
from foldrepair.geometry import orientation, partial
from foldrepair.repair import repair
from benchmarks.validate_ray import hit


class PipelineTests(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((19, 25))
        self.base = np.stack([x, y, x * 0.1 + y * 0.2], axis=2).astype(float)
        self.d = np.array([0.0, 0.0, 1.0])
        self.shift = np.clip((x - 5) * 2, 0, 18)
        t = np.arange(-32, 33) + self.shift[..., None]
        self.m7 = (((abs(t) <= 1) | (abs(t - 18) <= 1))).astype(float)
        self.ct = ((abs(t + 1) <= 2) | (abs(t - 17) <= 2)).astype(float) * 150

    def test_return_to_sheet(self):
        res = repair(self.ct, self.m7, (9, 1, 0))
        self.assertEqual(res.status, "candidate")
        self.assertLess(float(abs(res.delta + self.shift).max()), 1)
        self.assertGreater(res.metrics["supported"], 0.98)

    def test_unchanged_control(self):
        prob = np.broadcast_to(self.m7[:, 0:1], self.m7.shape)
        res = repair(self.ct, prob, (9, 0, 0))
        self.assertEqual(res.status, "keep")
        self.assertEqual(abs(res.delta).max(), 0)

    def test_missing_and_invalid(self):
        for bad in [self.m7 * 0, self.m7 * np.nan, self.m7 * 1.1, self.m7[:, :, :-1]]:
            with self.assertRaises(ValueError):
                repair(self.ct, bad, (9, 0, 0))

    def test_orientation(self):
        self.assertEqual(orientation(self.base, self.base, -self.d)["reversals"], 0)
        self.assertGreater(
            orientation(self.base, self.base[:, ::-1], -self.d)["wrong_normal"], 0
        )

    def test_reference_plane(self):
        p = self.base[1:-1:2, 1:-1:2] + np.array([0.5, 0.5, 7.15])
        np.testing.assert_allclose(hit(p, self.d, self.base), -7, atol=1.0e-6)
        np.testing.assert_allclose(hit(p, -self.d, self.base), 7, atol=1.0e-6)
        m = self.base.copy()
        m[5:10, 5:10] = -1
        self.assertFalse(np.isfinite(hit(p, self.d, m)[3, 3]))
        self.assertTrue(np.isnan(hit(p + 300, self.d, m)).all())

    def test_partial(self):
        valid = np.ones((25, 32), bool)
        valid[:, 18:] = False
        res = SimpleNamespace(
            status="review",
            support=valid,
            seed=(10, 5, 0),
            delta=np.full((25, 32), 16.0),
            metrics={"ambiguous": 0.0, "supported": 0.65},
        )
        self.assertEqual(partial(res), (0, 0, 24, 18))
        res.metrics["ambiguous"] = 0.8
        self.assertIsNone(partial(res))

    def test_write(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "preview.tifxyz"
            export_tifxyz(p, self.base, 0.25)
            np.testing.assert_array_equal(readmesh(p), self.base.astype("f4"))
            with self.assertRaises(ValueError):
                export_tifxyz(p, -self.base, 0.25)


if __name__ == "__main__":
    unittest.main()
