"""Make concise results tables for a public benchmark, excluding CT data and meshes."""

import json
from pathlib import Path
import csv
from benchmarks.trials import save_csv, OUT


def record():
    folder = OUT / "tables"
    folder.mkdir(exist_ok=True, parents=True)
    if (OUT / "sensitivity.csv").is_file():
        (folder / "sensitivity.csv").write_bytes((OUT / "sensitivity.csv").read_bytes())
    stats = []
    tests = []
    decisions = []
    for f in sorted(OUT.glob("*/summary.json")):
        meta = json.loads(f.read_text())
        decisions.append(
            {
                key: meta[key]
                for key in (
                    "case",
                    "scroll",
                    "decision",
                    "retained_fraction",
                    "tracked",
                    "ambiguous",
                    "supported",
                    "max_edge_change",
                    "reversals",
                    "wrong_normal",
                    "seconds",
                )
            }
        )
        for row in ["evaluation", "export_evaluation"]:
            for method, numbers in meta.get(row, {}).items():
                stats.append(
                    dict(case=meta["case"], scope=row, method=method, **numbers)
                )
        controlled = f.with_name("controlled.csv")
        if controlled.is_file():
            tests.extend(list(csv.DictReader(controlled.open())))
    for name, rows in [
        ("ray_scores", stats),
        ("displacements", tests),
        ("decisions", decisions),
    ]:
        save_csv(folder / (name + ".csv"), rows)


if __name__ == "__main__":
    record()
