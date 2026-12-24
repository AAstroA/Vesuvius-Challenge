# Vesuvius Challenge · FoldRepair

**Follow one papyrus sheet through a crossing in a CT scan.** When a surface trace drifts from one winding onto its neighbor, a flattened image can combine two different pages. FoldRepair uses one trusted point to follow the intended sheet and exports a new `tifxyz` patch for inspection in VC3D. The original trace stays untouched.

[Inspect the CT slices](results/inspect.html) · [Browse the repaired meshes](results/meshes/) · [Read the benchmark](results/README.md) · [Try your own patch](docs/usage.md) · [Explore the method](docs/method.md)

## See the repair

Follow the bright layer from left to right. In each row, the first two orange traces cross the dark gap. The green trace stays on the selected layer. Each row shows the same physical slice across all three methods.

![Two XY sections of PHerc. 139 at z = 4149 and 7390. The columns compare the original trace, nearest-surface adjustment and FoldRepair.](results/figures/crossings.png)

**Interactive inspection** · [Download the offline viewer](https://github.com/AAstroA/Vesuvius-Challenge/raw/refs/heads/main/results/inspect.html) and open it in a browser. Switch between the two crossings, scroll through 61 slices at each site and toggle each trace. No Python installation is needed for the viewer.

## What changed?

On the two complete patches, mean absolute distance to a [separate reconstruction of turn 42](https://github.com/AndreasHad04/pherc139-unrolled) fell by **87% and 89%**. The comparison measures geometric agreement in scan voxels. Lower values are better. The reference is approximate, and improved text legibility remains untested.

| PHerc. 139 region | Exported nodes | Original | Nearest surface | FoldRepair |
|---|---:|---:|---:|---:|
| [Crossing near z = 4149](results/cases/cross.json) | 100% | 10.37 | 10.27 | **1.35** |
| [Crossing near z = 7390](results/cases/test.json) | 100% | 12.42 | 11.23 | **1.40** |
| [Fold near z = 3545](results/cases/bend.json) | 51.0% | 14.63 | 14.42 | **1.87** |
| [Wider field including the first crossing](results/cases/field.json) | 60.5% | 4.74 | 4.12 | **0.96** |

Each row compares the methods on exactly the same exported nodes. **Coverage matters.** Counting excluded points at their original positions, the wider field improved from 6.94 to 4.65 voxels and the fold improved from 24.64 to 17.03. The wider field overlaps the first crossing.

The [complete benchmark](results/README.md) includes all eight windows across two scrolls. FoldRepair left three controls unchanged and withheld an ambiguous PHerc. 1447 repair for manual review. A starting point on the wrong layer can yield a plausible but incorrect surface. Use the optional second point to check sheet identity.

## Reproduce the results

Tested on an Apple Silicon CPU with Python 3.11. No GPU, model training or cloud credentials are required.

```bash
git clone https://github.com/AAstroA/Vesuvius-Challenge.git
cd Vesuvius-Challenge
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py --fetch --wide
```

The full run verifies **607 files** totaling about 910 MB. Omit `--wide` for six smaller windows. Once the files are cached, omit `--fetch` to run offline. The script runs the tests, reconstructs the patches, scores them and generates `runs/inspect.html`. The published results remain in [results/](results/).

For a quick check without downloading any scans, run `python -m unittest discover -v` after installing the dependencies.

## How it works

1. **Choose the sheet.** Select an anchor inside a small rectangle on the original mesh. Sample the CT and the m7 surface prediction along parallel rays.
2. **Follow connected material.** Match surface candidates on neighboring rays in both directions. Remove narrow links that join adjacent sheets.
3. **Refine and check.** A constrained graph cut balances CT evidence, surface predictions and smoothness. Geometry and support checks decide whether to export the full patch, export a smaller rectangle, keep the input or request manual review.

| Directory | Contents |
|---|---|
| [foldrepair/](foldrepair/) | Repair algorithm, graph solver, mesh I/O and command-line tool |
| [benchmarks/](benchmarks/) | Dataset manifest, comparisons, scoring and offline viewer generator |
| [results/](results/) | Four candidate meshes, comparison figures, all case summaries and CSV tables |
| [docs/](docs/) | [Usage guide](docs/usage.md), [algorithm and research references](docs/method.md) |
| [tests/](tests/) | Offline numerical, geometry and export checks |

## Sources and license

An independent contribution to the [Vesuvius Challenge Progress Prizes](https://scrollprize.org/prizes), motivated by [the community report on w046 and w058](https://github.com/ScrollPrize/villa/issues/3076). Development and testing used OpenAI Codex.

Original software is [MIT licensed](LICENSE). Scan-derived figures, viewer excerpts and example meshes use [Vesuvius Challenge data](https://scrollprize.org/data) under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [data credits and modifications](docs/method.md#research-and-attribution). Full CT volumes and third-party reference meshes are downloaded separately.
