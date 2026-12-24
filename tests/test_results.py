"""Check the published benchmark without fetching any scan data."""

import csv
import json
from pathlib import Path
import unittest

import numpy as np

from foldrepair.fetch import readmesh


ROOT = Path(__file__).resolve().parents[1] / "results"


def table(name):
    with (ROOT / "tables" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


class PublishedResultsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = {
            path.stem: json.loads(path.read_text())
            for path in (ROOT / "cases").glob("*.json")
        }

    def test_decisions_cover_all_cases(self):
        rows = table("decisions.csv")
        self.assertEqual(len(self.cases), 8)
        self.assertCountEqual([row["case"] for row in rows], self.cases)
        for row in rows:
            case = self.cases[row["case"]]
            self.assertEqual(case["decision"], row["decision"])
            self.assertEqual(case["retained_fraction"], float(row["retained_fraction"]))

    def test_meshes_match_export_rectangles_and_bounds(self):
        exports = {
            name for name, case in self.cases.items()
            if case["decision"] in {"candidate", "partial"}
        }
        paths = list((ROOT / "meshes").glob("*.tifxyz"))
        self.assertEqual(len(paths), 4)
        self.assertCountEqual([path.stem for path in paths], exports)
        for path in paths:
            with self.subTest(case=path.stem):
                case = self.cases[path.stem]
                r0, c0, r1, c1 = case["export_rc"]
                points = readmesh(path)
                self.assertEqual(points.shape, (r1 - r0 + 1, c1 - c0 + 1, 3))
                self.assertTrue(np.all(np.isfinite(points)))
                fraction = points.shape[0] * points.shape[1] / np.prod(case["shape"])
                self.assertAlmostEqual(fraction, case["retained_fraction"])
                meta = json.loads((path / "meta.json").read_text())
                self.assertEqual(meta["uuid"], path.name)
                bounds = [points.min(axis=(0, 1)), points.max(axis=(0, 1))]
                np.testing.assert_allclose(meta["bbox"], bounds, atol=1e-4, rtol=0)

    def test_score_table_matches_case_reports(self):
        scores = {
            (name, scope, method): values
            for name, case in self.cases.items()
            for scope in ("evaluation", "export_evaluation")
            for method, values in case.get(scope, {}).items()
        }
        rows = table("ray_scores.csv")
        keys = [(row["case"], row["scope"], row["method"]) for row in rows]
        self.assertCountEqual(keys, scores)
        for key, row in zip(keys, rows):
            for metric, value in scores[key].items():
                self.assertEqual(float(row[metric]), value, (key, metric))
