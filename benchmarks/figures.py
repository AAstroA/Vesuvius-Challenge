"""Plot native CT sections and interpolated density renders on the same coordinates."""

import os

os.environ.setdefault("MPLCONFIGDIR", str(__import__("pathlib").Path(".mpl").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from foldrepair.region import expand, read_case
from foldrepair.fetch import paths
from benchmarks.trials import OUT
import json

RED = "#ff956a"
GREEN = "#23f1be"
BG = "#101a22"
WHITE = "#f1f5f5"
GREY = "#b2c5cf"


def segments(p, z):
    # Slice triangles in physical XYZ. Using mesh-index contouring would
    # incorrectly compare the two surfaces at different physical z values.
    ta = np.stack((p[:-1, :-1], p[1:, :-1], p[:-1, 1:]), axis=2)
    tb = np.stack((p[1:, 1:], p[1:, :-1], p[:-1, 1:]), axis=2)
    tris = np.concatenate([ta, tb]).reshape(-1, 3, 3)
    v = tris[..., 2]
    tri = tris[(v.min(1) <= z) & (v.max(1) > z)]
    end = np.roll(tri, 1, axis=1)
    take = (tri[..., 2] <= z) != (end[..., 2] <= z)
    a, b = tri[take], end[take]
    cut = a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
    return cut[:, :2].reshape(-1, 2, 2)


def panel(ax, ct, origin, xyz, z, limits, col):
    x, y = origin[:2]
    im = ct[int(z - origin[2])]
    ax.imshow(
        im,
        vmin=25,
        vmax=170,
        cmap="gray",
        extent=(x - 0.5, x + im.shape[1] - 0.5, y + im.shape[0] - 0.5, y - 0.5),
        interpolation="bilinear",
    )
    lines = segments(xyz, z + 0.001)
    ax.add_collection(
        LineCollection(lines, linewidths=2.1, colors="#0d1420", alpha=0.8)
    )
    ax.add_collection(LineCollection(lines, linewidths=1.16, colors=col))
    x0, x1, y0, y1 = limits
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_axis_off()
    ax.plot([x0 + 7, x0 + 7 + 250 / 9.362], [y1 - 6, y1 - 6], c=WHITE, lw=2.2)
    ax.text(
        x0 + 7,
        y1 - 9,
        "250 µm",
        fontsize=8,
        color=WHITE,
        weight="medium",
        bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.4),
    )


def sections():
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5), facecolor=BG)
    fig.subplots_adjust(
        left=0.035, right=0.965, top=0.785, bottom=0.119, hspace=0.53, wspace=0.04
    )
    fig.text(
        0.035,
        0.925,
        "Following one sheet through two crossings",
        fontsize=21,
        weight="bold",
        color=WHITE,
    )
    fig.text(
        0.035,
        0.87,
        "PHerc. 139   /   w046     •     Same CT slice across each row     •     Source geometry in orange, proposed repair in green",
        fontsize=12,
        color=GREY,
    )
    for row, (name, z, lims) in enumerate(
        [
            ("cross", 4149, (3714, 3900, 2342, 2438)),
            ("test", 7390, (3731, 3893, 2516, 2600)),
        ]
    ):
        p, d, ct, _, o = read_case(name)
        data = np.load(OUT / name / "profiles.npz")
        s = json.loads((OUT / name / "summary.json").read_text())
        for col, (method, title) in enumerate(
            [
                ("input", "Original trace"),
                ("snap15", "Nearest surface"),
                ("output", "One-anchor repair"),
            ]
        ):
            q = p + data[method][..., None] * d
            tint = GREEN if col == 2 else RED
            a = ax[row, col]
            panel(a, ct, o, q, z, lims, tint)
            a.set_title(
                title + "    /    z = " + str(z),
                fontsize=11.2,
                color=WHITE,
                loc="left",
                pad=9,
                weight="medium",
            )
            if "evaluation" in s:
                e = s["evaluation"][method]
                a.text(
                    0,
                    -0.14,
                    f"Mean error over patch    {e['mae']:.2f} voxels",
                    fontsize=10,
                    color=tint,
                    transform=a.transAxes,
                )
    fig.text(
        0.035,
        0.035,
        "CT data © Vesuvius Challenge   •   20250728140407, 9.362 µm   •   Error along parallel rays against an independent turn 42 reconstruction, an approximate reference.",
        fontsize=9.6,
        color=GREY,
    )
    fig.savefig(OUT / "crossings.png", dpi=150, facecolor=BG)
    plt.close(fig)


def surface_view():
    from benchmarks.wide import sample_chunks

    name = "field"
    data = np.load(OUT / name / "profiles.npz")
    meta = json.loads((OUT / name / "summary.json").read_text())
    a, b, c, e = meta["export_rc"]
    cut = np.s_[a : c + 1, b : e + 1]
    fig, ax = plt.subplots(2, 3, figsize=(14, 9.3), facecolor=BG)
    fig.subplots_adjust(
        left=0.035, right=0.965, top=0.827, bottom=0.115, hspace=0.22, wspace=0.04
    )
    fig.text(
        0.035,
        0.937,
        "A wider view of the PHerc. 139 repair",
        fontsize=21,
        weight="bold",
        color=WHITE,
    )
    fig.text(
        0.035,
        0.889,
        f"{meta['area_mm2']:.1f} mm² exported   /   {meta['retained_fraction']:.1%} of sampled nodes retained   /   Identical CT window and rendering settings",
        fontsize=12,
        color=GREY,
    )
    d = data["d"]
    p = data["p"][cut]
    ref = data["reference"][cut][..., 1]
    for j, (k, title) in enumerate(
        [
            ("input", "Original trace"),
            ("snap15", "Nearest surface"),
            ("output", "One-anchor repair"),
        ]
    ):
        q = p + d * data[k][cut][..., None]
        # Render the same five-voxel slab at native resolution on all meshes.
        high = expand(q, 5)
        image = sample_chunks(
            paths(139)[0], high[:, :, None, :] + d * np.arange(-4, 1)[:, None]
        ).mean(-1)
        ax[0, j].imshow(image, cmap="gray", vmin=40, vmax=160, interpolation="bilinear")
        ax[0, j].set_title(
            title, fontsize=12, weight="medium", color=WHITE, loc="left", pad=10
        )
        diff = abs(data[k][cut] - ref)
        ax[1, j].imshow(diff, vmin=0, vmax=22, cmap="magma", interpolation="nearest")
        e0 = meta["export_evaluation"][k]
        ax[1, j].set_title(
            f"Mean   {e0['mae']:.2f} voxels       /       p95   {e0['p95']:.2f}",
            fontsize=11,
            color=GREEN if j == 2 else WHITE,
            loc="left",
            pad=9,
        )
    for a0 in ax.flat:
        a0.set_axis_off()
    fig.text(
        0.035,
        0.068,
        "Top   /   CT texture sampled on each mesh. A dark central gap coincides with the sheet crossing. No ink model was used.",
        color=GREY,
        fontsize=10,
    )
    fig.text(
        0.035,
        0.033,
        "Bottom   /   Absolute distance to the external turn 42 reconstruction on the same rays. Purple is near zero. Pale yellow is 22 voxels or more.",
        color=GREY,
        fontsize=10,
    )
    fig.savefig(OUT / "surface.png", dpi=140, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    sections()
    import sys

    if "--wide" in sys.argv:
        surface_view()
