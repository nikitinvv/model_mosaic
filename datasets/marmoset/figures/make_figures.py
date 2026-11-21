#!/usr/bin/env python
"""Marmoset figures from the slices saved by extract_slices.py.

Every slice gets zoom places in two levels: a box on the slice (zoom 1)
and a smaller box inside each zoom 1 (zoom 2).  Zoom places are picked
automatically (most detailed tissue windows) and saved in zooms.json, so
they can be moved by hand and the figures redrawn.

Layouts:
  rows     slice on the left, zoom 1 row and zoom 2 row on the right
  stacked  slice on top, zoom 1 row under it, zoom 2 row under that

    python make_figures.py SLICES_DIR OUT_DIR
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from scipy import ndimage

PX = 1.9                       # micron per voxel
DPI = 450
FS = 22                        # base font size, points
OUTLINE = [pe.withStroke(linewidth=4, foreground="black")]
CROP_R = 5300                  # keep this radius (px) around the axis
CENTER = 6144                  # axis = N/2 (N = 12288)
Z_RANGE = (500, 14700)         # rows of the stitched volume that hold tissue
HORIZONTAL = [2810, 6401, 8550, 10547]   # z of the horizontal slices
ZOOMS = [2400, 800, 260]       # window side of each zoom level, px
BARS = [1000, 200, 50]         # scale bar of each zoom level, micron
MARKS = ["", "′", "″"]          # label suffix of each zoom level
GREY = (3.35e-5, 5e-5)         # display range, all panels
TISSUE = 3.65e-5               # between the medium (3.4e-5) and tissue (4.0e-5) peaks
COLOURS = ["#ffb000", "#00c0ff", "#ff4080", "#7CFC00", "#c080ff"]

PARAMS = [
    "Marmoset brain, scans 180-186, 19-BM, Nov 2026",
    "Filtered white beam (>70 keV), propagation distance 1.62 m, pixel 1.9 µm",
    "7 vertical scans × 12801 projections over 360° (off-axis), detector 7168 × 2748",
    "Raw data 3.5 TB (7 × 0.5 TB); stitched 4.7 TB, Paganin 4.7 TB, reconstruction 9.1 TB",
    "Dark/flat (per-projection flat interpolation), dezinger, ring removal (fw, σ=1, 8 levels, off in the outer 1000 px); stitch + 360°→180° fold",
    "Paganin α = 8e-5, FBP ramp (tomocupy), slow gain gradient removed (degree 3); volume 15054 × 12288² voxels (28.6 × 23.3² mm)",
]


# --------------------------------------------------------------- data
def load(sdir, name):
    img = np.load(f"{sdir}/{name}.npy").astype(np.float32)
    if name.startswith("xy"):
        img = np.ascontiguousarray(np.rot90(img, -1))   # 90 deg clockwise
        frame = (CENTER - CROP_R, CENTER + CROP_R, CENTER - CROP_R, CENTER + CROP_R)
    else:
        frame = (Z_RANGE[0], min(Z_RANGE[1], img.shape[0]),
                 CENTER - CROP_R, CENTER + CROP_R)
    return img, frame


def grey(img, frame):
    """one grey range for tissue: inside the crop, above the medium"""
    r0, r1, c0, c1 = frame
    s = img[r0:r1:8, c0:c1:8]
    s = s[np.isfinite(s)]
    return np.percentile(s, [1, 99.7])


def tissue_mask(img, frame, b=8):
    """tissue (brighter than the medium) on a b-binned copy of the crop"""
    r0, r1, c0, c1 = frame
    s = img[r0:r1, c0:c1]
    h, w = s.shape[0] // b * b, s.shape[1] // b * b
    s = s[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
    s = ndimage.gaussian_filter(s, 2)
    m = s > TISSUE
    return ndimage.binary_erosion(m, iterations=2), s


def detail(img, frame, b=4):
    r0, r1, c0, c1 = frame
    s = img[r0:r1, c0:c1]
    h, w = s.shape[0] // b * b, s.shape[1] // b * b
    s = s[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
    g = ndimage.gaussian_gradient_magnitude(s, 1.5)
    return g


def pick(img, frame, n, size, inside=None, avoid=()):
    """n windows of side `size` with the most detail, all tissue, apart"""
    r0, r1, c0, c1 = inside or frame
    b = 8
    m, _ = tissue_mask(img, (r0, r1, c0, c1), b)
    g = detail(img, (r0, r1, c0, c1), b)
    g = g[:m.shape[0], :m.shape[1]]
    k = max(1, size // b)
    frac = ndimage.uniform_filter(m.astype(float), k)
    score = ndimage.uniform_filter(g, k) * (frac > 0.9)
    out = []
    taken = np.zeros_like(score, bool)
    for _ in range(n):
        s = np.where(taken, -1, score)
        i, j = np.unravel_index(np.argmax(s), s.shape)
        if s[i, j] <= 0:
            break
        y0 = r0 + i * b - size // 2
        x0 = c0 + j * b - size // 2
        y0 = int(np.clip(y0, r0, r1 - size)); x0 = int(np.clip(x0, c0, c1 - size))
        out.append((y0, y0 + size, x0, x0 + size))
        sep = int(1.3 * k)
        taken[max(0, i - sep):i + sep, max(0, j - sep):j + sep] = True
    return out


def zooms_for(img, frame, n):
    """[(level 1 box, level 2 box, ...), ...]: each box inside the last"""
    res = []
    for z1 in pick(img, frame, n, ZOOMS[0]):
        chain = [z1]
        for size in ZOOMS[1:]:
            outer = chain[-1]
            z = pick(img, frame, 1, size, inside=outer)
            if not z:                          # the centre of the outer box
                y0 = outer[0] + (outer[1] - outer[0] - size) // 2
                x0 = outer[2] + (outer[3] - outer[2] - size) // 2
                z = [(y0, y0 + size, x0, x0 + size)]
            chain.append(z[0])
        res.append(tuple(chain))
    return res


def move_zoom(chain, img, frame, dy, dx):
    """shift the level-1 box by (dy, dx) px and pick the inner levels again"""
    r0, r1, c0, c1 = chain[0]
    new = [(r0 + dy, r1 + dy, c0 + dx, c1 + dx)]
    for size in ZOOMS[1:]:
        z = pick(img, frame, 1, size, inside=new[-1])
        if not z:
            o = new[-1]
            y0 = o[0] + (o[1] - o[0] - size) // 2
            x0 = o[2] + (o[3] - o[2] - size) // 2
            z = [(y0, y0 + size, x0, x0 + size)]
        new.append(z[0])
    return new


# ------------------------------------------------------------- drawing
def bare(ax, col=None):
    ax.set_xticks([]); ax.set_yticks([]); ax.set_facecolor("black")
    for s in ax.spines.values():
        s.set_edgecolor(col or "black"); s.set_linewidth(4 if col else 0)


def text(ax, x, y, s, col="white", size=FS, **kw):
    ax.text(x, y, s, color=col, fontsize=size, fontweight="bold",
            path_effects=OUTLINE, transform=ax.transAxes, **kw)


def scalebar(ax, um, w, h):
    L = um / PX
    lab = f"{um // 1000} mm" if um >= 1000 else f"{um} µm"
    x1, y = w * 0.93, h * 0.94
    t = max(w, h) * 0.012
    ax.add_patch(Rectangle((x1 - L, y - t), L, t, fc="white", ec="black", lw=1))
    ax.text(x1 - L / 2, y - 2 * t, lab, color="white", fontsize=FS * 0.85,
            fontweight="bold", ha="center", va="bottom", path_effects=OUTLINE)


def show(ax, img, box, lo, hi, bar_um, col=None, tag=None):
    r0, r1, c0, c1 = box
    ax.imshow(img[r0:r1, c0:c1], cmap="gray", vmin=lo, vmax=hi,
              interpolation="antialiased")
    bare(ax, col)
    scalebar(ax, bar_um, c1 - c0, r1 - r0)
    if tag:
        text(ax, 0.03, 0.97, tag, col, FS * 1.5, va="top")


def mark(ax, box, frame, col, tag=None, lw=3):
    r0, r1, c0, c1 = box
    ax.add_patch(Rectangle((c0 - frame[2], r0 - frame[0]), c1 - c0, r1 - r0,
                           fill=False, ec=col, lw=lw))
    if tag:
        ax.text(c1 - frame[2], r0 - frame[0], " " + tag, color=col,
                fontsize=FS * 1.3, fontweight="bold", va="top",
                path_effects=OUTLINE)


def params_block(fig, rect):
    ax = fig.add_axes(rect); ax.axis("off")
    half = (len(PARAMS) + 1) // 2
    for col, lines in enumerate((PARAMS[:half], PARAMS[half:])):
        ax.text(0.01 + 0.5 * col, 0.9, "\n".join(lines), color="white",
                fontsize=FS * 0.8, va="top", ha="left", linespacing=1.5,
                transform=ax.transAxes)


def slice_row(fig, spec, img, frame, zooms, lo, hi, letter, title):
    """layout 'rows': slice, then one row of panels per zoom level"""
    asp = (frame[3] - frame[2]) / (frame[1] - frame[0])
    n, L = len(zooms), len(ZOOMS)
    g = spec.subgridspec(L, 2 + n, width_ratios=[L * asp, 0.22] + [1] * n,
                         wspace=0.02, hspace=0.02)
    ax = fig.add_subplot(g[:, 0])
    show(ax, img, frame, lo, hi, 2000)
    text(ax, 0.01, 0.99, letter, size=FS * 1.4, va="top")
    text(ax, 0.99, 0.99, title, size=FS * 0.9, ha="right", va="top")
    mag_labels(fig, [g[k, 1] for k in range(L)], frame)
    for j, chain in enumerate(zooms):
        draw_chain(fig, [g[k, 2 + j] for k in range(L)], ax, frame, img, chain,
                   lo, hi, COLOURS[j % len(COLOURS)], f"{letter}{j + 1}")


def draw_chain(fig, specs, ax0, frame, img, chain, lo, hi, col, t, first=False):
    """box on the slice, then each zoom level with the next level's box;
    the first chain of a row also gets each level's magnification"""
    mark(ax0, chain[0], frame, col, t)
    for k, (spec, box) in enumerate(zip(specs, chain)):
        a = fig.add_subplot(spec)
        show(a, img, box, lo, hi, BARS[k], col, t + MARKS[k])

        if k + 1 < len(chain):
            mark(a, chain[k + 1], box, "white", lw=2)


def mag_labels(fig, specs, frame):
    """the magnification of each zoom level, left of its row"""
    for k, spec in enumerate(specs):
        a = fig.add_subplot(spec); a.axis("off")
        m = (frame[3] - frame[2]) / ZOOMS[k]
        a.text(0.5, 0.5, f"{m:.0f}×" if m >= 10 else f"{m:.1f}×", color="white",
               fontsize=FS * 1.5, fontweight="bold", ha="center", va="center",
               rotation=90, transform=a.transAxes)


def fig_rows(path, rows, lo, hi):
    """rows: [(img, frame, zooms, letter, title)]; one 'rows' block each"""
    W = 30.0
    hs = []
    for img, frame, zooms, *_ in rows:
        asp = (frame[3] - frame[2]) / (frame[1] - frame[0])
        hs.append(W / (len(ZOOMS) * asp + 0.22 + len(zooms)) * len(ZOOMS))
    P = 1.6                                         # parameter block, inches
    H = sum(hs) + P + 0.2 * len(rows)
    fig = plt.figure(figsize=(W, H), facecolor="black")
    g = fig.add_gridspec(len(rows), 1, height_ratios=hs, left=0.003, right=0.997,
                         top=0.997, bottom=(P + 0.1) / H, hspace=0.04)
    for k, (img, frame, zooms, letter, title) in enumerate(rows):
        slice_row(fig, g[k], img, frame, zooms, lo, hi, letter, title)
    params_block(fig, [0, 0, 1, P / H])
    fig.savefig(path, dpi=DPI, facecolor="black",
                pil_kwargs={"quality": 92, "optimize": True})
    plt.close(fig)
    print("wrote", path, flush=True)


def fig_stacked(path, img, frame, zooms, lo, hi, letter, title):
    n = len(zooms)
    W = 24.0
    asp = (frame[3] - frame[2]) / (frame[1] - frame[0])
    hs = [W * 0.62 / asp] + [W / n] * len(ZOOMS)
    P = 1.6
    H = sum(hs) + P + 0.4
    fig = plt.figure(figsize=(W, H), facecolor="black")
    g = fig.add_gridspec(1 + len(ZOOMS), n + 1, height_ratios=hs,
                         width_ratios=[0.22] + [1] * n, left=0.003, right=0.997,
                         top=0.997, bottom=(P + 0.1) / H, hspace=0.03, wspace=0.03)
    ax = fig.add_subplot(g[0, 1:])
    show(ax, img, frame, lo, hi, 2000)
    text(ax, 0.20, 0.99, letter, size=FS * 1.4, va="top")
    text(ax, 0.80, 0.99, title, size=FS, ha="right", va="top")
    mag_labels(fig, [g[1 + k, 0] for k in range(len(ZOOMS))], frame)
    for j, chain in enumerate(zooms):
        draw_chain(fig, [g[1 + k, 1 + j] for k in range(len(ZOOMS))], ax, frame, img,
                   chain, lo, hi, COLOURS[j % len(COLOURS)], f"{letter}{j + 1}")
    params_block(fig, [0, 0, 1, P / H])
    fig.savefig(path, dpi=DPI, facecolor="black",
                pil_kwargs={"quality": 92, "optimize": True})
    plt.close(fig)
    print("wrote", path, flush=True)


# ---------------------------------------------------------------- main
def main():
    sdir, odir = sys.argv[1], sys.argv[2]
    os.makedirs(odir, exist_ok=True)
    zfile = f"{odir}/zooms.json"
    saved = json.load(open(zfile)) if os.path.exists(zfile) else {}

    names = sorted(f[:-4] for f in os.listdir(sdir)
                   if f[:3] in ("xz_", "yz_") and f.endswith(".npy"))
    names += [f"xy_z{z}" for z in HORIZONTAL
              if os.path.exists(f"{sdir}/xy_z{z}.npy")]
    only = sys.argv[3] if len(sys.argv) > 3 else None   # e.g. "xy": only those
    imgs, lo, hi = {}, None, None
    if only:
        names = [n for n in names if n.startswith(only)]
    for nm in names:
        img, frame = load(sdir, nm)
        nz = 5 if nm.startswith("xy") else 4
        if nm not in saved:
            saved[nm] = zooms_for(img, frame, nz)
        imgs[nm] = (img, frame, [tuple(map(tuple, z)) for z in saved[nm]])
    lo, hi = GREY
    json.dump(saved, open(zfile, "w"), indent=1)

    def title(nm):
        ax, v = nm.split("_")
        return {"xy": f"XY  (z = {v[1:]})", "xz": f"XZ  (y = {v[1:]})",
                "yz": f"YZ  (x = {v[1:]})"}[ax]

    # 1. vertical slices (XZ and YZ), 4 zoom places
    vert = [n for n in names if not n.startswith("xy")]
    for nm in vert:
        img, frame, z = imgs[nm]
        fig_rows(f"{odir}/vertical_{nm}_rows.jpg", [(img, frame, z, "a", title(nm))], lo, hi)
    # 2. horizontal slices, 5 zoom places
    for nm in [n for n in names if n.startswith("xy")]:
        img, frame, z = imgs[nm]
        fig_rows(f"{odir}/horizontal_{nm}_rows.jpg", [(img, frame, z, "a", title(nm))], lo, hi)
    # 3. all three orientations: through the middle, and shifted
    for tag, (xy, xz, yz) in {"middle": ("xy_z8550", "xz_y6144", "yz_x6144"),
                              "shifted": ("xy_z6401", "xz_y6751", "yz_x5551")}.items():
        if all(n in imgs for n in (xy, xz, yz)):
            rows = [(*imgs[n][:2], imgs[n][2][:4], L, title(n))
                    for n, L in ((xy, "a"), (xz, "b"), (yz, "c"))]
            fig_rows(f"{odir}/ortho_{tag}.jpg", rows, lo, hi)


if __name__ == "__main__":
    main()
