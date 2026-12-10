#!/usr/bin/env python
"""8-bit versions of the container-cropped volume and of the brain-only volume.

  rec_bin8x8_crop_8bit/        window = [PC] percentile of the
                               container interior (high contrast) (liquid + brain); 0 outside
  rec_bin8x8_crop_brain_8bit/  window = [PB] percentile of the brain
                               voxels (high contrast); brain -> 1..255, removed -> 0
value = lo + (u8 - 1) / 254 * (hi - lo) for u8 >= 1 (see README.txt).
"""
import glob
import os
import time
from concurrent.futures import ThreadPoolExecutor

import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M = "/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
SRC = M + "/rec_bin8x8_crop"
MASK = os.environ.get("MASK", "/local/vnikitin_brain_ws_post.npy")
BZ0 = int(os.environ.get("BZ0", 220))     # brain volume starts here (top slices: bubble artifacts)
pool = ThreadPoolExecutor(32)
t0 = time.time()

fs = sorted(glob.glob(SRC + "/rec_*.tiff"))
nz = len(fs)
ny, nx = tifffile.imread(fs[0]).shape
v = np.empty((nz, ny, nx), np.float32)
list(pool.map(lambda i: v.__setitem__(i, tifffile.imread(fs[i])), range(nz)))
mask = np.unpackbits(np.load(MASK))[:v.size].reshape(v.shape).astype(bool)
inside = v != 0
mask[:BZ0] = False
print(f"read {v.shape}, brain {mask.mean():.3f}, interior {inside.mean():.3f}  "
      f"[{time.time() - t0:.0f}s]", flush=True)

sub = (slice(None, None, 3),) * 3                 # percentiles on a subsample
vi = v[sub][inside[sub]]
vi = vi[vi > 1.5e-5]                              # air (bubble) saturates to 1
vb = v[sub][mask[sub]]
PC = [float(x) for x in os.environ.get("PC", "1 99.8").split()]   # crop window percentiles
PB = [float(x) for x in os.environ.get("PB", "1 99.5").split()]   # brain window percentiles
win_c = np.percentile(vi, PC)
win_b = np.percentile(vb, PB)
print("window crop ", win_c, "\nwindow brain", win_b, flush=True)

fig, ax = plt.subplots(1, 2, figsize=(16, 5))
for a, vals, w, t in [(ax[0], vi, win_c, "container interior"), (ax[1], vb, win_b, "brain")]:
    a.hist(vals, bins=400, log=True)
    for x in w:
        a.axvline(x, color="r")
    a.set_title(f"{t}: window {w[0]:.3e} .. {w[1]:.3e}")
plt.tight_layout()
plt.savefig(W + "/hist_8bit.png", dpi=60)


def to8(a, keep, w):
    u = np.clip((a - w[0]) / (w[1] - w[0]), 0, 1) * 254 + 1
    return np.where(keep, np.rint(u), 0).astype(np.uint8)


for name, keepvol, w, z0 in [("rec_bin8x8_crop_8bit", inside, win_c, 0),
                             ("rec_bin8x8_crop_brain_8bit", mask, win_b, BZ0)]:
    out = f"{M}/{name}"
    os.makedirs(out, exist_ok=True)
    list(pool.map(lambda z: tifffile.imwrite(f"{out}/rec_{z - z0:05d}.tiff",
                                             to8(v[z], keepvol[z], w)), range(z0, nz)))
    with open(out + "/README.txt", "w") as f:
        f.write(f"uint8 from rec_bin8x8_crop slices [{z0},{nz}) -> {nz - z0} x {ny} x {nx}; "
                f"rec_00000 = rec_bin8x8_crop slice {z0}; 0 = removed; "
                f"value = {w[0]:.6e} + (u8 - 1) / 254 * ({w[1]:.6e} - {w[0]:.6e})\n")
    print("wrote", out, f"[{time.time() - t0:.0f}s]", flush=True)

# preview of the 8-bit result
fig, ax = plt.subplots(2, 4, figsize=(28, 14))
for row, name, z0 in [(ax[0], "rec_bin8x8_crop_8bit", 0), (ax[1], "rec_bin8x8_crop_brain_8bit", BZ0)]:
    out = f"{M}/{name}"
    n = nz - z0
    for a, k in zip(row[:3], [n // 5, n // 2, 4 * n // 5]):
        a.imshow(tifffile.imread(f"{out}/rec_{k:05d}.tiff"), cmap="gray", vmin=0, vmax=255)
        a.set_title(f"{name} {k}")
    sec = np.stack([tifffile.imread(f"{out}/rec_{z:05d}.tiff")[ny // 2] for z in range(0, n, 2)])
    row[3].imshow(sec, cmap="gray", vmin=0, vmax=255, aspect=2)
    row[3].set_title(name + " XZ")
for a in ax.flat:
    a.axis("off")
plt.tight_layout()
plt.savefig(W + "/preview_8bit.png", dpi=32)
