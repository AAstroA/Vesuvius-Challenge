"""Generate an offline scientific viewer from the two fixed physical CT windows."""

import json, base64, io
from PIL import Image
from benchmarks.figures import segments
from foldrepair.region import read_case
from benchmarks.trials import OUT
from pathlib import Path
import numpy as np


def prepare(name, z0, box):
    p, d, ct, _, o = read_case(name)
    data = np.load(OUT / name / "profiles.npz")
    meta = json.loads((OUT / name / "summary.json").read_text())
    x, y, w, h = box
    crop = ct[
        z0 - o[2] - 30 : z0 - o[2] + 31,
        y - o[1] : y - o[1] + h,
        x - o[0] : x - o[0] + w,
    ]
    assert crop.shape == (61, h, w)
    buf = io.BytesIO()
    Image.fromarray(crop.reshape(-1, w)).save(buf, format="PNG")
    methods = ["input", "snap15", "output"]
    all_slices = []
    for z in range(z0 - 30, z0 + 31):
        paths = []
        for k in methods:
            xy = segments(p + d * data[k][..., None], z + 0.001) - np.array(
                [x - 0.5, y - 0.5]
            )
            steps = xy[(xy.max(1) >= 0).all(1) & (xy.min(1) < [w, h]).all(1)]
            paths.append(np.round(steps, 2).tolist())
        all_slices.append(paths)
    return dict(
        raw=base64.b64encode(buf.getvalue()).decode(),
        z=z0,
        w=w,
        h=h,
        x=x,
        y=y,
        error=[round(meta["evaluation"][k]["mae"], 2) for k in methods],
        lines=all_slices,
    )


if __name__ == "__main__":
    cases = [
        prepare("cross", 4149, (3706, 2325, 208, 122)),
        prepare("test", 7390, (3710, 2497, 208, 122)),
    ]
    (OUT / "inspect.html").write_text(
        Path(__file__)
        .with_name("inspect_template.html")
        .read_text()
        .replace("/*DATA*/", json.dumps(cases, separators=(",", ":")))
    )
