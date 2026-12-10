#!/usr/bin/env python
"""Slide figure (16:9) of rec12: horizontal slice + vertical slice (rotated,
z left -> right); below, two rows of square zoom chains (4x, then 16x = full
resolution), and the parameter table on the right.
Run on tomdet (sees /gdata):  python figure.py OUT.png   (--mock: layout only)"""
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
matplotlib.rcParams.update({"font.size": 17, "axes.titlesize": 18, "axes.labelsize": 17})
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

AN = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis"
FN = f"{AN}/tomobank/rec12.h5"
args = [a for a in sys.argv[1:] if not a.startswith("--")]
OUT = args[0] if args else "/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12/rec12_summary.png"
MOCK = "--mock" in sys.argv
PIX = 1.889e-3                                 # mm per px
JOIN = (21573, 22573)                          # blend band (rec12 slices)
S = 8                                          # overview stride
W4, H4 = 3500, 2300                            # zoom boxes (px, on-screen width x height): 8x
W16, H16 = 875, 575                            # 32x (full resolution)

if MOCK:
    NZ, NY, NX = 40859, 20852, 21116
else:
    d = h5py.File(FN, "r")["exchange/data"]
    NZ, NY, NX = d.shape
yc, xc = NY // 2, NX // 2


def mock(shape):
    return np.full(shape, 0.5, np.float32)


def rows(z_list, y, x0=0, x1=None, step=1):
    """d[z, y, x0:x1:step] for many z (threads)"""
    z_list = list(z_list)
    if MOCK:
        return mock((len(z_list), len(range(x0, x1 if x1 is not None else NX, step))))

    def one(z):
        with h5py.File(FN, "r") as g:
            return g["exchange/data"][z, y, x0:x1:step]
    with ThreadPoolExecutor(32) as p:
        return np.stack(list(p.map(one, z_list)))


def edge_x(row):
    """last column of the sample along a row (well above background)"""
    if MOCK:
        return NX - 700
    v = row[row != 0]
    idx = np.where(row > 0.5 * np.median(v))[0]
    return int(idx.max()) if idx.size else NX - 700


def span(c, w, n, frac=0.5):
    """[a, a+w) with c at fraction `frac`, kept inside [0, n)"""
    a = int(min(max(c - frac * w, 0), n - w))
    return a, a + w


print("reading", flush=True)
xz = rows(range(0, NZ, S), yc, step=S)                     # vertical overview (z, x)
zh = 20000                                                 # horizontal slice, mid-height
h = mock((NY, NX)) if MOCK else d[zh]
hov = h[::S, ::S]
zj = (JOIN[0] + JOIN[1]) // 2
zb = 32000                                                 # vertical set 2: full2, border
xe_h = edge_x(h[yc])
xe_v = edge_x(rows([zb], yc)[0])

# chains: kind, title, 4x box, 16x box (r0, r1, c0, c1)
#   h: rows y, cols x      v (rotated): rows x, cols z
chains = []
for kind, title, cz_or_y, cx, frac in (
        ("h", "horizontal, inside", yc - 3000, xc + 2500, 0.5),
        ("v", "vertical, join", zj, xc, 0.5),
        ("h", "horizontal, border", yc, xe_h, 0.75),
        ("v", "vertical, border (full2)", zb, xe_v, 0.75)):
    if kind == "h":
        b4 = (*span(cz_or_y, H4, NY), *span(cx, W4, NX, frac))
        b16 = (*span(cz_or_y, H16, NY), *span(cx, W16, NX, frac))
    else:
        b4 = (*span(cx, H4, NX, frac), *span(cz_or_y, W4, NZ))
        b16 = (*span(cx, H16, NX, frac), *span(cz_or_y, W16, NZ))
    chains.append((kind, title, b4, b16))


def crop(kind, b, step):
    r0, r1, c0, c1 = b
    if kind == "h":
        return h[r0:r1:step, c0:c1:step]
    return rows(range(c0, c1, step), yc, r0, r1, step).T       # (x, z)


print("reading zooms", flush=True)
zooms = [(crop(k, b4, 1), crop(k, b16, 1)) for k, _, b4, b16 in chains]   # full resolution
v = xz[xz != 0]
lo, hi = (0, 1) if MOCK or not v.size else np.percentile(v, [1, 99.5])

fig = plt.figure(figsize=(32, 18))
# left column: sample photo + parameters;  right: slices + zooms
outer = fig.add_gridspec(1, 2, width_ratios=[1, 4.3], wspace=0.01,
                         left=0.01, right=0.962, top=0.93, bottom=0.01)
lcol = outer[0].subgridspec(2, 1, height_ratios=[0.42, 1], hspace=0.03)
left = outer[1].subgridspec(2, 1, height_ratios=[1.45, 1.65], hspace=0.1)
top = left[0].subgridspec(1, 2, width_ratios=[NY / NX, NZ / NX], wspace=0.16)
zz2 = left[1].subgridspec(2, 1, hspace=0.03)
zr = [zz2[0].subgridspec(1, 4, wspace=0.03), zz2[1].subgridspec(1, 4, wspace=0.03)]
SETCOL = [("cyan", "magenta"), ("lime", "red")]               # set 1, set 2: (4x, 16x)


def show(ax, img, title, extent, inside=False):
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, extent=extent, interpolation="antialiased")
    if inside:                                 # label in the panel (saves height)
        ax.text(0.02, 0.97, title, transform=ax.transAxes, ha="left", va="top", color="white",
                fontsize=17, bbox=dict(facecolor="black", alpha=0.55, pad=3, lw=0))
    else:
        ax.set_title(title)
    if MOCK:
        ax.text(0.5, 0.5, "image placeholder", transform=ax.transAxes, ha="center",
                va="center", color="0.25")


def scalebar(ax, mm, color="white", fs=18, top=False):
    """scale bar of `mm` millimetres, bottom right, in pixel data coordinates"""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()            # y inverted (image)
    L = mm / PIX
    w, h = x1 - x0, y0 - y1
    xr = x1 - 0.05 * w; xl = xr - L; yb = (y1 + 0.17 * h) if top else (y0 - 0.07 * h)
    ax.add_patch(mpatches.Rectangle((xl - 0.015 * w, yb - 0.075 * h), L + 0.03 * w, 0.12 * h,
                                    fc="black", alpha=0.6, lw=0))
    ax.plot([xl, xr], [yb, yb], color=color, lw=6, solid_capstyle="butt")
    lab = f"{mm:g} mm" if mm >= 1 else f"{mm * 1000:g} \u00b5m"
    ax.text((xl + xr) / 2, yb - 0.015 * h, lab, color=color, fontsize=fs, ha="center", va="bottom")


def box(ax, b, color, label=None):
    r0, r1, c0, c1 = b
    ax.add_patch(mpatches.Rectangle((c0, r0), c1 - c0, r1 - r0, fill=False, ec=color, lw=2.5))
    if label:
        ax.text(c0, r0 - 200, label, color=color, fontsize=22, weight="bold", va="bottom", bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))


def frame(ax, color):
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(3.5)


def extent(b):
    r0, r1, c0, c1 = b
    return [c0, c1, r1, r0]


# overviews
axh = fig.add_subplot(top[0])
show(axh, hov, f"horizontal slice z = {zh}", [0, NX, NY, 0])
axh.axhline(yc, color="yellow", lw=1, ls=":")
axh.set_xlabel("x [px]"); axh.set_ylabel("y [px]")
scalebar(axh, 10)
axv = fig.add_subplot(top[1])
show(axv, xz.T, f"vertical slice y = {yc} (yellow line), z left -> right", [0, NZ, NX, 0])
for zz in JOIN:
    axv.axvline(zz, color="orange", lw=1.2, ls="--")
axv.axvline(zh, color="yellow", lw=1, ls=":")
axv.text(JOIN[0] - 5300, 1850, "full", color="orange", fontsize=22, bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
axv.text(JOIN[1] + 800, 1850, "full2", color="orange", fontsize=22, bbox=dict(facecolor="black", alpha=0.6, pad=2, lw=0))
axv.set_xlabel("z [px]"); axv.set_ylabel("x [px]")
scalebar(axv, 10, top=True)

# two rows of square zooms: row s = set s+1: [h 4x, h 16x, v 4x, v 16x]
for i, (kind, title, b4, b16) in enumerate(chains):
    s, j = i // 2, i % 2
    c4, c16 = SETCOL[s]
    box(axh if kind == "h" else axv, b4, c4, str(s + 1))
    z4, z16 = zooms[i]
    ax = fig.add_subplot(zr[s][2 * j])
    show(ax, z4, f"{s + 1}: {title}, 8x", extent(b4), inside=True)
    box(ax, b16, c16); frame(ax, c4)
    if kind == "v":
        for zz in JOIN:
            if b4[2] <= zz <= b4[3]:
                ax.axvline(zz, color="orange", lw=1.2, ls="--")
    ax.set_xticks([]); ax.set_yticks([])
    scalebar(ax, 1)
    ax = fig.add_subplot(zr[s][2 * j + 1])
    show(ax, z16, f"{s + 1}: 32x (full resolution)", extent(b16), inside=True)
    frame(ax, c16)
    ax.set_xticks([]); ax.set_yticks([])
    scalebar(ax, 0.25)

# table
lines = [
    ("Big sandstone,", "bold"),
    ("full + full2 stitched", "bold"),
    ("APS 19-BM, FACT micro-CT", ""),
    ("proposal 1026094", ""),
    ("", ""),
    ("ACQUISITION", "bold"),
    ("40 scans: full 22 (11 x 2)", ""),
    ("        + full2 18 (9 x 2)", ""),
    ("2026-11-05 20:21 -> 11-06 08:51", ""),
    ("15.8 min per scan", ""),
    ("total: 10.7 h", "bold"),
    ("  (full 5.9 h + full2 4.8 h)", ""),
    ("18001 projections / 360 deg", ""),
    ("~20 fps, exposure 25 ms (centre)", ""),
    ("  / 15 ms (border)", ""),
    ("pixel size: 1.889 um", "bold"),
    ("energy > 70 keV (Ge filter)", ""),
    ("distance 604 mm", ""),
    ("frame 2748 x 8192 px, uint16", ""),
    ("raw data: 32.5 TB", "bold"),
    ("", ""),
    ("RECONSTRUCTION", "bold"),
    ("Paganin + FBP, 360 deg off-axis", ""),
    ("full : 23936 x 20850 x 20850", ""),
    ("       41.6 TB", ""),
    ("full2: 19686 x 20852 x 20852", ""),
    ("       34.2 TB", ""),
    (f"rec12: {NZ} x {NY} x {NX}", "bold"),
    (f"       {NZ * NY * NX * 4 / 1e12:.1f} TB (float32)", "bold"),
    (f"       {NZ * PIX:.1f} x {NY * PIX:.1f} x {NX * PIX:.1f} mm", "bold"),
    ("", ""),
    ("PROCESSING", "bold"),
    ("11 GPUs (tomo2-5)", ""),
    ("I/O to /gdata via MPI", ""),
    ("  (tomdet, tomo4)", ""),
    ("full2: Paganin 1.9 h, FBP 4.6 h", ""),
    ("rec12 assembly 5.6 h", ""),
]
ax = fig.add_subplot(lcol[0]); ax.axis("off")
ax.imshow(plt.imread("/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12/sample_photo.jpg"))
ax.set_title("sample (big sandstone)")
ax = fig.add_subplot(lcol[1]); ax.axis("off")
FS = 17
for i, (t, w) in enumerate(lines):
    ax.annotate(t, xy=(0.02, 1), xycoords="axes fraction", xytext=(0, -i * FS * 1.27),
                textcoords="offset points", va="top", family="monospace", fontsize=FS,
                weight=w or "normal")
plt.savefig(OUT, dpi=200)
print("saved", OUT, flush=True)
