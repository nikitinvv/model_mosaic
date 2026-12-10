#!/usr/bin/env python
"""Mouse brain figure: three orthogonal slices of rec.h5 with zoomed regions
and scale bars.  Reads the .npy slices written by fetch_slices.py.

    python make_figure.py DIR [--pixel-um 1.86] [--out mouse_brain_ortho]

One full-width row per slice: the slice (rotated 90 deg, own 1 mm bar) at
the row's height, then four square zoomed regions (200 um bars), each framed in its box's colour.  All panels
share one grey scale.  Writes OUT.png (300 dpi) and OUT.pdf.
"""
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe

OUTLINE = [pe.withStroke(linewidth=3, foreground="black")]

p = argparse.ArgumentParser()
p.add_argument("dir")
p.add_argument("--pixel-um", type=float, default=1.86)
p.add_argument("--out", default="mouse_brain_ortho")
p.add_argument("--dpi", type=int, default=300)
a = p.parse_args()
PX = a.pixel_um

# letter, title, file, slice crop (r0, r1, c0, c1),
# zoomed regions [((r0, r1, c0, c1), colour), ...] in full-slice pixels
PANELS = [
    ("a", "XY  (z = 5400)", "axial_z5400.npy", (0, 5120, 1000, 4100), [
        ((700, 1500, 2050, 2850), "#ffb000"),     # vessel streaks, cortex
        ((1550, 2350, 3050, 3850), "#ffe066"),    # right side, vessels
        ((2500, 3300, 2700, 3500), "#ff7b00"),    # centre right, vessels
        ((3150, 3950, 1450, 2250), "#ffd0a0"),    # lower fissure
    ]),
    ("b", "XZ  (y = 2560)", "coronal_y2560.npy", (150, 8250, 1000, 4450), [
        ((6300, 7100, 1250, 2050), "#00c0ff"),    # cerebellar folia
        ((1750, 2550, 1800, 2600), "#0080ff"),    # vessels by the ventricle
        ((450, 1250, 1750, 2550), "#7fe0ff"),     # olfactory bulb
        ((4900, 5700, 3000, 3800), "#3050ff"),    # vessels at the edge
    ]),
    ("c", "YZ  (x = 2700)", "sagittal_x2700_step1.npy", (550, 7750, 0, 5120), [
        ((4300, 5100, 3600, 4400), "#ff4080"),    # ventricle, choroid plexus
        ((6200, 7000, 1700, 2500), "#c0306a"),    # vessels, ventricle edge
        ((2900, 3700, 2250, 3050), "#ff99bb"),    # midline, ventricle
        ((4300, 5100, 700, 1500), "#ff60e0"),     # choroid plexus
    ]),
]


def window(img):
    # tissue only: above half the bright end (scale-free, so it holds for
    # any Paganin alpha)
    t = img[img > 0.5 * np.percentile(img, 99)]
    return np.percentile(t, [0.5, 99.8])


def scalebar(ax, length_um, img_w, img_h, label, frac=0.04):
    """White bar with its length above it, right-aligned in the lower right
    corner, in pixel coords."""
    L = length_um / PX
    x1 = img_w * (1 - frac)
    y = img_h * (1 - frac)
    h = max(img_h, img_w) * 0.012
    ax.add_patch(Rectangle((x1 - L, y - h), L, h,
                           fc="white", ec="black", lw=0.8))
    ax.text(x1, y - 2 * h, label, color="white",
            ha="right", va="bottom", fontsize=12, fontweight="bold",
            path_effects=OUTLINE)


def label(ax, x, y, s, colour, size, transform=None, **kw):
    ax.text(x, y, s, color=colour, fontsize=size, fontweight="bold",
            path_effects=OUTLINE, transform=transform or ax.transData, **kw)


def bare(ax):
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_facecolor("black")


def rot_box(box, frame):
    """A box (r0, r1, c0, c1) inside frame (r0, r1, c0, c1), as an
    (x, y, w, h) rectangle in the frame rotated 90 deg counter-clockwise:
    (row, col) -> (frame width - 1 - col, row)."""
    r0, r1, c0, c1 = box
    fr0, _, fc0, fc1 = frame
    return r0 - fr0, (fc1 - fc0) - (c1 - fc0), r1 - r0, c1 - c0


def panel(fig, spec, img, frame, lo, hi, bar_um, bar_txt, tag, col):
    ax = fig.add_subplot(spec)
    r0, r1, c0, c1 = frame
    sub = np.rot90(img[r0:r1, c0:c1])
    ax.imshow(sub, cmap="gray", vmin=lo, vmax=hi, interpolation="antialiased")
    bare(ax)
    scalebar(ax, bar_um, sub.shape[1], sub.shape[0], bar_txt)
    if tag:
        label(ax, 0.03, 0.96, tag, col, 16, ax.transAxes, va="top")
    for s_ in ax.spines.values():
        s_.set_edgecolor(col or "black"); s_.set_linewidth(3 if col else 0)
    return ax


def box(ax, inner, frame, col, text=None, size=13):
    x, y, w, h = rot_box(inner, frame)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=col, lw=2))
    if text:
        label(ax, x + w + 0.01 * ax.get_xlim()[1], y, text, col, size, va="top")


def main():
    imgs = [np.load(f"{a.dir}/{f}") for _, _, f, *_ in PANELS]
    lo, hi = window(imgs[0])                    # one grey scale for all

    # every row is W wide: the slice at the row's height (so a wide slice
    # takes more of its row) and nz square zooms of the same height
    W, GAP = 26.0, 0.15                         # inches
    nz = max(len(r) for *_, r in PANELS)
    aspects = [(c[1] - c[0]) / (c[3] - c[2]) for *_, c, _ in PANELS]
    heights = [W / (asp + nz) for asp in aspects]
    fig = plt.figure(figsize=(W, sum(heights) + GAP * (len(PANELS) - 1)),
                     facecolor="black")
    outer = fig.add_gridspec(len(PANELS), 1, height_ratios=heights,
                             hspace=GAP * len(PANELS) / sum(heights),
                             left=0.002, right=0.998, top=0.998, bottom=0.002)

    for k, ((L, title, _, frame, regions), img, asp) in \
            enumerate(zip(PANELS, imgs, aspects)):
        row = outer[k].subgridspec(1, 1 + nz,
                                   width_ratios=[asp] + [1] * nz,
                                   wspace=0.012)
        ax = panel(fig, row[0, 0], img, frame, lo, hi, 1000, "1 mm",
                   None, None)
        label(ax, 0.01, 0.98, L, "white", 20, ax.transAxes, va="top")
        ax.text(0.99, 0.98, title, transform=ax.transAxes, color="white",
                fontsize=13, ha="right", va="top", path_effects=OUTLINE)
        for j, (zoom, col) in enumerate(regions):
            t = f"{L}{j + 1}"
            box(ax, zoom, frame, col, t)
            panel(fig, row[0, 1 + j], img, zoom, lo, hi, 200, "200 µm",
                  t, col)

    fig.savefig(f"{a.out}.png", dpi=a.dpi, facecolor="black")
    fig.savefig(f"{a.out}.pdf", dpi=a.dpi, facecolor="black")
    print(f"{a.out}.png  {a.out}.pdf  window [{lo:.3g}, {hi:.3g}]  "
          f"{PX} um/px")


if __name__ == "__main__":
    main()
