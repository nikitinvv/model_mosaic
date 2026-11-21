#!/usr/bin/env python
"""Full-resolution vertical (XZ) slices of rec12 through the whole height, as
float32 tiffs, plus full-resolution PNG crops across the full/full2 join.
Run on tomdet:  python extract_slices.py"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AN = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/big_sandstone_rec12"
FN = f"{AN}/rec12.h5"
OUT = f"{AN}/slices"
FIG = "/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12"
JOIN = (21573, 22573)
PIX = 1.889e-3
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
with h5py.File(FN, "r") as f:
    d = f["exchange/data"]
    NZ, NY, NX = d.shape
    off = np.array([d.id.get_chunk_info_by_coord((z, 0, 0)).byte_offset for z in range(NZ)], np.int64)
print(f"rec12 {NZ, NY, NX}; offsets in {time.time() - t0:.0f}s", flush=True)
fd = os.open(FN, os.O_RDONLY)
row_bytes = NX * 4

for y in (5000, NY // 2, 15000):
    t = time.time()
    xz = np.empty((NZ, NX), np.float32)

    def one(z):
        b = os.pread(fd, row_bytes, int(off[z]) + y * row_bytes)
        xz[z] = np.frombuffer(b, np.float32)

    with ThreadPoolExecutor(64) as p:
        list(p.map(one, range(NZ)))
    fn = f"{OUT}/rec12_xz_y{y:05d}.tiff"
    tifffile.imwrite(fn, xz, bigtiff=True)
    print(f"y={y}: {xz.shape} -> {fn} ({xz.nbytes / 1e9:.1f} GB) in {time.time() - t:.0f}s", flush=True)
    if y != NY // 2:
        continue
    # full-resolution crops across the join (centre slice)
    v = xz[::8, ::8][xz[::8, ::8] != 0]
    lo, hi = np.percentile(v, [1, 99.5])
    zc = (JOIN[0] + JOIN[1]) // 2
    for name, (z0, z1, x0, x1) in {
            "join_overview": (JOIN[0] - 2500, JOIN[1] + 2500, 0, NX),
            "join_centre_fullres": (zc - 1200, zc + 1200, NX // 2 - 2000, NX // 2 + 2000),
            "join_edge_fullres": (zc - 1200, zc + 1200, NX - 4400, NX - 400)}.items():
        img = xz[z0:z1, x0:x1].T                              # z left -> right
        step = max(1, img.shape[1] // 4000)
        img = img[::step, ::step]
        h_in = 12 * img.shape[0] / img.shape[1]
        fig, ax = plt.subplots(figsize=(16, max(4, h_in + 1.2)))
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, interpolation="nearest", aspect="equal",
                  extent=[z0 * PIX, z1 * PIX, x1 * PIX, x0 * PIX])
        for zz in JOIN:
            if z0 <= zz <= z1:
                ax.axvline(zz * PIX, color="orange", lw=1, ls="--")
        ax.set_xlabel("z [mm]"); ax.set_ylabel("x [mm]")
        ax.set_title(f"rec12 vertical slice y = {y}, {name.replace('_', ' ')}"
                     f"{'' if step == 1 else f' (1/{step})'}; dashed: blend band full -> full2")
        plt.tight_layout()
        plt.savefig(f"{FIG}/rec12_{name}.png", dpi=110)
        plt.close(fig)
        print("  figure", name, img.shape, flush=True)
os.close(fd)
print(f"done in {time.time() - t0:.0f}s", flush=True)
