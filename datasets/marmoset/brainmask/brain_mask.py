#!/usr/bin/env python
"""Keep only the brain in the binned marmoset volume: container, liquid,
sponges, air -> 0.  Writes  <out>/rec_XXXXX.tiff  (float32, 0 outside the
brain) and  <out>_mask/mask_XXXXX.tiff  (uint8).

Mask: per-slice threshold at liquid level + margin (the liquid is brighter in
the sponge layer at the bottom), inside the container, opened to cut thin
streaks, largest 3D component, regrown, holes filled; computed at 2x and
refined at full resolution in a band around the boundary.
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

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = sys.argv[1]
OUT = sys.argv[2]
FIG = sys.argv[3]
MARGIN = float(os.environ.get("MARGIN", 0.30e-5))   # above the liquid level
BG_MIN = 3.50e-5                                    # liquid floor (air at the top)
R_IN = 630                                          # container interior radius (full bin8 px)
pool = ThreadPoolExecutor(32)
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def pmap(f, items):
    return list(pool.map(f, items))


fs = sorted(glob.glob(f"{SRC}/rec_*.tiff"))
nz = len(fs)
ny, nx = tifffile.imread(fs[0]).shape
v = np.empty((nz, ny, nx), np.float32)


def rd(i):
    v[i] = tifffile.imread(fs[i])


pmap(rd, range(nz))
log("read", v.shape)

# ---- coarse (2x) mask ----
cz = nz // 2
c = v[:cz * 2].reshape(cz, 2, ny // 2, 2, nx // 2, 2).mean((1, 3, 5))
s = ndi.gaussian_filter(c, 1.5)
cy, cx = ny // 4, nx // 4
yy, xx = np.mgrid[:ny // 2, :nx // 2]
r = np.hypot(yy - cy, xx - cx)
disk = r < R_IN / 2
ann = (r > 0.82 * R_IN / 2) & (r < 0.98 * R_IN / 2)
bg = np.array([np.percentile(s[z][ann], 20) for z in range(cz)])
bg = np.maximum(ndi.median_filter(bg, 9), BG_MIN)
T = bg + MARGIN
log("liquid level: mid", f"{np.median(bg):.3e}", "max", f"{bg.max():.3e}")
m = (s > T[:, None, None]) & disk[None]
mo = ndi.binary_opening(m, iterations=3)
lab, n = ndi.label(mo)
sz = np.bincount(lab.ravel())
sz[0] = 0
big = np.argmax(sz)
log(f"{n} components; largest {sz[big]} voxels, next {np.sort(sz)[-5:-1][::-1]}")
core = lab == big
del lab, mo
# regrow what the opening removed, only inside the threshold mask
core = ndi.binary_dilation(core, iterations=4, mask=m)
core = ndi.binary_closing(core, iterations=2)
core = ndi.binary_fill_holes(core)
for z in range(cz):                                   # pockets open in 3D but closed in-plane
    core[z] = ndi.binary_fill_holes(core[z])
log("coarse mask", f"{core.mean():.3f} of volume")
del s, m

# ---- full resolution: refine in a band around the coarse boundary ----
up = np.zeros((nz, ny, nx), bool)
up[:cz * 2] = core.repeat(2, 0).repeat(2, 1).repeat(2, 2)
Tz = np.empty(nz)
Tz[:cz * 2] = T.repeat(2)
Tz[cz * 2:] = T[-1]
mask = np.empty_like(up)


def refine(z):
    if not up[max(z - 2, 0):z + 3].any():
        mask[z] = False
        return
    sl = ndi.gaussian_filter(v[z], 1.0)
    inner = ndi.binary_erosion(up[z], iterations=3)
    outer = ndi.binary_dilation(up[z], iterations=3)
    mz = inner | (outer & (sl > Tz[z]))
    mz = ndi.binary_opening(mz, iterations=1) | inner
    mask[z] = ndi.binary_fill_holes(mz)


pmap(refine, range(nz))
del up
# drop specks the refinement may have added
lab, n = ndi.label(mask)
sz = np.bincount(lab.ravel())
sz[0] = 0
mask = lab == np.argmax(sz)
del lab
log("full mask", f"{mask.mean():.3f} of volume, slices", int(mask.any((1, 2)).argmax()), "-",
    nz - 1 - int(mask.any((1, 2))[::-1].argmax()))

# ---- figure ----
lo, hi = -6e-6, 5.1e-5
ks = [int(f * nz) for f in (0.02, 0.06, 0.09, 0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.9, 0.93, 0.95)]
fig, ax = plt.subplots(4, 4, figsize=(24, 24))
for a, k in zip(ax.flat, ks):
    a.imshow(v[k], cmap="gray", vmin=lo, vmax=hi)
    a.contour(mask[k], [0.5], colors="r", linewidths=0.7)
    a.set_title(f"slice {k}")
for a, (name, img, msk) in zip(ax.flat[12:], [
        ("XZ", v[:, ny // 2], mask[:, ny // 2]), ("YZ", v[:, :, nx // 2], mask[:, :, nx // 2]),
        ("XZ masked", np.where(mask[:, ny // 2], v[:, ny // 2], 0), None),
        ("YZ masked", np.where(mask[:, :, nx // 2], v[:, :, nx // 2], 0), None)]):
    a.imshow(img, cmap="gray", vmin=lo, vmax=hi)
    if msk is not None:
        a.contour(msk, [0.5], colors="r", linewidths=0.7)
    a.set_title(name)
plt.tight_layout()
plt.savefig(FIG, dpi=40)
log("figure", FIG)

# ---- write ----
os.makedirs(OUT, exist_ok=True)
os.makedirs(OUT + "_mask", exist_ok=True)


def wr(z):
    tifffile.imwrite(f"{OUT}/rec_{z:05d}.tiff", np.where(mask[z], v[z], 0).astype(np.float32))
    tifffile.imwrite(f"{OUT}_mask/mask_{z:05d}.tiff", mask[z].astype(np.uint8))


pmap(wr, range(nz))
log("wrote", nz, "slices to", OUT)
