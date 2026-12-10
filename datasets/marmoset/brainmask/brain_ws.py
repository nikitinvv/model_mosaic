#!/usr/bin/env python
"""Brain-only mask of the container-cropped marmoset volume by marker-based
watershed on the gradient (computed at 2x, upsampled).

  brain markers : clearly above the local liquid level, opened (kills streaks)
  liquid markers: clearly at liquid level, plus outside the container
  watershed on |grad| decides the uncertain band by the strongest edges.

Writes a comparison figure; with --write also the tiffs.
"""
import glob
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import watershed

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M = "/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
SRC = M + "/rec_bin8x8_crop"
OUT = M + "/rec_bin8x8_crop_brain"
HI = float(os.environ.get("HI", 0.40e-5))     # brain marker: above liquid by
LO = float(os.environ.get("LO", 0.12e-5))     # liquid marker: below liquid + LO
OPEN = int(os.environ.get("OPEN", 3))         # opening of brain markers (2x px)
pool = ThreadPoolExecutor(32)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


fs = sorted(glob.glob(SRC + "/rec_*.tiff"))
nz = len(fs)
ny, nx = tifffile.imread(fs[0]).shape
v = np.empty((nz, ny, nx), np.float32)
list(pool.map(lambda i: v.__setitem__(i, tifffile.imread(fs[i])), range(nz)))
log("read", v.shape)

# ---- 2x ----
cz, cy, cx = nz // 2, ny // 2, nx // 2
c = v[:cz * 2, :cy * 2, :cx * 2].reshape(cz, 2, cy, 2, cx, 2).mean((1, 3, 5))
inside = ndi.binary_erosion(c != 0, iterations=3)          # container interior
s = ndi.gaussian_filter(c, 1.0)

# liquid level as a smooth field L(z, r): median of likely-liquid voxels per
# (z-band, radius) bin, iterated once with the first brain estimate removed
yy, xx = np.mgrid[:cy, :cx]
ctr = np.array(ndi.center_of_mass(inside[cz // 2]))
r = np.hypot(yy - ctr[0], xx - ctr[1])
rb = np.minimum((r // 20).astype(int), int(r[inside[cz // 2]].max() // 20))
nrb = rb.max() + 1
zb = np.arange(cz) // 8
nzb = zb.max() + 1


def liquid_field(exclude):
    L = np.full((nzb, nrb), np.nan)
    for b in range(nzb):
        zs = slice(b * 8, min((b + 1) * 8, cz))
        ok = inside[zs] & ~exclude[zs]
        vals = s[zs][ok]
        rr = np.broadcast_to(rb, ok.shape)[ok]
        for k in range(nrb):
            sel = vals[rr == k]
            if sel.size > 200:
                L[b, k] = np.median(sel)
    # fill bins under the brain: along r from the nearest valid radius outward,
    # then along z
    for b in range(nzb):
        row = L[b]
        good = np.isfinite(row)
        if good.sum() >= 2:
            L[b] = np.interp(np.arange(nrb), np.where(good)[0], row[good])
    for k in range(nrb):
        col = L[:, k]
        good = np.isfinite(col)
        if good.any():
            L[:, k] = np.interp(np.arange(nzb), np.where(good)[0], col[good])
    L = ndi.median_filter(L, (3, 3))
    return L[zb][:, rb]                    # (cz, cy, cx) via broadcasting


first = s > np.percentile(s[inside], 50) + 0.3e-5      # rough brain
first = ndi.binary_dilation(first, iterations=3)
L = liquid_field(first)
d = s - L
fg0 = (d > HI) & inside
L = liquid_field(ndi.binary_dilation(fg0, iterations=3))
d = s - L
log("liquid field done; d percentiles", np.percentile(d[inside], [5, 50, 95]))

EDGE = int(os.environ.get("EDGE", 10))          # band along the wall = liquid (2x px)
core_in = ndi.binary_erosion(inside, iterations=EDGE)
fg = ndi.binary_opening((d > HI) & core_in, iterations=OPEN)
lab, n = ndi.label(fg)
sz = np.bincount(lab.ravel())
sz[0] = 0
fg = lab == np.argmax(sz)                         # only the brain itself
log(f"brain markers: {n} comps, kept the largest, {fg.mean():.3f}")
bgm = (ndi.binary_erosion((d < LO) & inside, iterations=2)) | ~core_in
markers = np.zeros(c.shape, np.int32)
markers[bgm] = 1
markers[fg] = 2
del lab
grad = ndi.gaussian_gradient_magnitude(c, 1.5).astype(np.float32)
ws = watershed(grad, markers)
brain = ws == 2
del ws, markers, grad
lab, n = ndi.label(brain)
sz = np.bincount(lab.ravel())
sz[0] = 0
brain = lab == np.argmax(sz)
del lab
brain = ndi.binary_fill_holes(brain)
for z in range(cz):
    brain[z] = ndi.binary_fill_holes(brain[z])
brain = ndi.binary_opening(brain, iterations=1)
log(f"coarse brain {brain.mean():.3f}")

# ---- upsample (smooth) ----
mask = np.zeros((nz, ny, nx), bool)


def up(z):
    k = min(z // 2, cz - 1)
    sl = brain[k].astype(np.float32)
    mask[z, :cy * 2, :cx * 2] = ndi.zoom(sl, 2, order=1) > 0.5


list(pool.map(up, range(nz)))
np.save("/local/vnikitin_brain_ws.npy", np.packbits(mask))
log("mask", f"{mask.mean():.3f}")

# ---- figure: old (threshold) vs new (watershed) ----
lo, hi = -6e-6, 5.1e-5
old = M + "/rec_bin8x8_brain_mask"
y0, x0 = 85, 73                         # crop offsets (rec_bin8x8_crop/README.txt)
ks = [40, 169, 282, 564, 846, 1128, 1410, 1598, 1692, 1740]
fig, ax = plt.subplots(len(ks) + 2, 3, figsize=(18, 6 * (len(ks) + 2)))
for row, k in zip(ax, ks):
    om = tifffile.imread(f"{old}/mask_{k:05d}.tiff")[y0:y0 + ny, x0:x0 + nx].astype(bool)
    row[0].imshow(v[k], cmap="gray", vmin=lo, vmax=hi)
    row[0].contour(om, [0.5], colors="c", linewidths=0.6)
    row[0].contour(mask[k], [0.5], colors="r", linewidths=0.8)
    row[0].set_title(f"slice {k}: cyan old, red new")
    row[1].imshow(np.where(om, v[k], 0), cmap="gray", vmin=lo, vmax=hi)
    row[1].set_title("old (threshold)")
    row[2].imshow(np.where(mask[k], v[k], 0), cmap="gray", vmin=lo, vmax=hi)
    row[2].set_title("new (watershed)")
for row, name in zip(ax[len(ks):], ["XZ", "YZ"]):
    img = v[:, ny // 2] if name == "XZ" else v[:, :, nx // 2]
    mk = mask[:, ny // 2] if name == "XZ" else mask[:, :, nx // 2]
    row[0].imshow(img, cmap="gray", vmin=lo, vmax=hi)
    row[0].contour(mk, [0.5], colors="r", linewidths=0.8)
    row[1].imshow(np.where(mk, img, 0), cmap="gray", vmin=lo, vmax=hi)
    row[2].imshow(np.where(~mk, img, 0), cmap="gray", vmin=lo, vmax=hi)
    row[0].set_title(name)
    row[1].set_title(name + " brain")
    row[2].set_title(name + " removed")
for a in ax.flat:
    a.axis("off")
plt.tight_layout()
plt.savefig(W + f"/brain_ws{os.environ.get('TAG', '')}.png", dpi=32)
log("figure")

if "--write" in sys.argv:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(OUT + "_mask", exist_ok=True)

    def wr(z):
        tifffile.imwrite(f"{OUT}/rec_{z:05d}.tiff", np.where(mask[z], v[z], 0).astype(np.float32))
        tifffile.imwrite(f"{OUT}_mask/mask_{z:05d}.tiff", mask[z].astype(np.uint8))

    list(pool.map(wr, range(nz)))
    log("wrote", nz, "to", OUT)
