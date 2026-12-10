#!/usr/bin/env python
"""Bin-4 versions of the bin-8 products, slice by slice (run on tomodata2):
  rec_bin4x4_crop_8bit/        container removed (same circle fit, x2)
  rec_bin4x4_crop_brain_8bit/  brain only (bin-8 brain mask upsampled x2)
Same crop (x2) and the same 8-bit windows as the bin-8 folders."""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import tifffile
from scipy import ndimage as ndi

W = "/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M = "/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
SRC = M + "/rec_bin4x4"
# bin-8 crop (crop_container.py / rec_bin8x8_crop/README.txt)
WALL8, Z1_8, Y0_8, X0_8, NY8, NX8, NZ8 = 75, 1752, 85, 73, 1374, 1378, 1752
WIN_C = (3.032452e-05, 4.649938e-05)        # rec_bin8x8_crop_8bit/README.txt
WIN_B = (3.702773e-05, 4.675205e-05)        # rec_bin8x8_crop_brain_8bit/README.txt
t0 = time.time()

fit = np.load(W + "/wall_outer.npy")                     # z8, cx8, cy8, Rout8 (full bin-8 frame)
g = (fit[:, 0] > 100) & (fit[:, 0] < 1780)
pc = [np.polyfit(fit[g, 0], fit[g, i], 2) for i in (1, 2, 3)]
mask8 = np.unpackbits(np.load(M + "/brain_mask_bin8_crop.npy"))[:NZ8 * NY8 * NX8]
mask8 = mask8.reshape(NZ8, NY8, NX8).astype(bool)
nz4, ny4, nx4 = 2 * Z1_8, 2 * NY8, 2 * NX8
y0, x0 = 2 * Y0_8, 2 * X0_8
yy, xx = np.mgrid[y0:y0 + ny4, x0:x0 + nx4].astype(np.float32)
OUT_C, OUT_B = M + "/rec_bin4x4_crop_8bit", M + "/rec_bin4x4_crop_brain_8bit"
os.makedirs(OUT_C, exist_ok=True)
os.makedirs(OUT_B, exist_ok=True)


def to8(a, keep, w):
    u = np.clip((a - w[0]) / (w[1] - w[0]), 0, 1) * 254 + 1
    return np.where(keep, np.rint(u), 0).astype(np.uint8)


def one(z4):
    z8 = (z4 + 0.5) / 2 - 0.5                           # bin-4 slice centre in bin-8 units
    cx, cy, ro = [np.polyval(p, z8) for p in pc]
    cx, cy, rc = 2 * cx + 0.5, 2 * cy + 0.5, 2 * (ro - WALL8)
    a = tifffile.imread(f"{SRC}/rec_{z4:05d}.tiff")[y0:y0 + ny4, x0:x0 + nx4]
    inside = (yy - cy) ** 2 + (xx - cx) ** 2 < rc ** 2
    m8 = mask8[min(z4 // 2, NZ8 - 1)].astype(np.float32)
    brain = (ndi.zoom(m8, 2, order=1) > 0.5) & inside
    tifffile.imwrite(f"{OUT_C}/rec_{z4:05d}.tiff", to8(a, inside, WIN_C))
    tifffile.imwrite(f"{OUT_B}/rec_{z4:05d}.tiff", to8(a, brain, WIN_B))
    return z4


done = 0
with ThreadPoolExecutor(48) as pool:
    for _ in pool.map(one, range(nz4)):
        done += 1
        if done % 200 == 0 or done == nz4:
            print(f"{done}/{nz4}  {time.time() - t0:.0f}s", flush=True)
for out, w, what in [(OUT_C, WIN_C, "container removed"), (OUT_B, WIN_B, "brain only")]:
    with open(out + "/README.txt", "w") as f:
        f.write(f"uint8, {what}; from rec_bin4x4 slices [0,{nz4}), y [{y0},{y0 + ny4}), "
                f"x [{x0},{x0 + nx4}) (= bin-8 crop x2) -> {nz4} x {ny4} x {nx4}; 0 = removed; "
                f"value = {w[0]:.6e} + (u8 - 1) / 254 * ({w[1]:.6e} - {w[0]:.6e})\n")
print("done", time.time() - t0)
