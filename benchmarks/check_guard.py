"""Integration test for the optional second trusted point and mesh round trip."""

from pathlib import Path
import tempfile
import numpy as np
from foldrepair.region import readmesh
from foldrepair.repair_patch import process
from foldrepair.fetch import CACHE, paths


def run():
    ct, pred, m = (CACHE / "s3" / k for k in paths(139))
    with tempfile.TemporaryDirectory() as work:
        a, b = Path(work) / "correct", Path(work) / "conflicting"
        r = process(m, ct, pred, [68, 62, 80, 74], [74, 63], a, check=(74, 64, 0))
        assert r["status"] == "candidate"
        np.testing.assert_array_equal(
            readmesh(a / "repair.tifxyz"), readmesh(Path("runs/cross/cross.tifxyz"))
        )
        r = process(m, ct, pred, [248, 59, 258, 69], [253, 68], b, check=(253, 60, 0))
        assert r["status"] == "review" and not (b / "repair.tifxyz").exists()
        print(
            "Second point blocked a wrong-side seed. Discrepancy %.2f voxels."
            % r["check_error"]
        )


if __name__ == "__main__":
    run()
