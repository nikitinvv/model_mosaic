#!/usr/bin/env python
"""rec12 binned 8x8x8 as 8-bit tiffs (window 0..2e-4 -> 0..255, clipped),
from rec12_bin4x4.h5 (mean of 2x2x2).
  python bin8_tiffs.py OUTDIR [WORKERS]"""
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np
import tifffile

SRC = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank/rec12_bin4x4.h5"
OUT = sys.argv[1]
W = int(sys.argv[2]) if len(sys.argv) > 2 else 16
LO, HI = 0.0, 2e-4


def one(k):
    fn = f"{OUT}/rec12_bin8x8_8bit_{k:05d}.tiff"
    if os.path.exists(fn):
        return k
    with h5py.File(SRC, "r") as f:
        d = f["exchange/data"]
        _, ny, nx = d.shape
        a = d[2 * k:2 * k + 2, :ny // 2 * 2, :nx // 2 * 2].astype(np.float32)
    b = a.reshape(2, ny // 2, 2, nx // 2, 2).mean((0, 2, 4))
    b = np.rint(np.clip((b - LO) / (HI - LO), 0, 1) * 255).astype(np.uint8)
    tifffile.imwrite(fn + ".tmp", b, photometric="minisblack")
    os.rename(fn + ".tmp", fn)
    return k


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with h5py.File(SRC, "r") as f:
        nz, ny, nx = f["exchange/data"].shape
    n = nz // 2
    print(f"{SRC} {nz, ny, nx} -> {n} tiffs of {ny // 2} x {nx // 2} in {OUT}", flush=True)
    t0 = time.time()
    with Pool(W) as p:
        for i, _ in enumerate(p.imap_unordered(one, range(n), chunksize=8), 1):
            if i % 500 == 0 or i == n:
                print(f"{i}/{n}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print("done", flush=True)
