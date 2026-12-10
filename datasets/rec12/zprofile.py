#!/usr/bin/env python
"""Brightness / contrast along z of a rec.h5: every STEP-th slice, the mean,
std and 5/50/95 percentiles inside the central part of the sample cylinder
(central rows only, to keep the read small).  Saves an .npy table.
  python zprofile.py REC.h5 OUT.npy [STEP]"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

fn, out = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 32
f = h5py.File(fn, "r")
d = f["exchange/data"]
nz, ny, nx = d.shape
y0, y1 = ny // 2 - 1024, ny // 2 + 1024
xx = np.arange(nx) - nx / 2
yy = np.arange(y0, y1)[:, None] - ny / 2
core = np.hypot(yy, xx[None]) < 0.40 * nx                # well inside the cylinder


def one(z):
    with h5py.File(fn, "r") as g:
        s = g["exchange/data"][z, y0:y1, :]
    v = s[core]
    return z, v.mean(), v.std(), *np.percentile(v[::7], [5, 50, 95])


t = time.time()
with ThreadPoolExecutor(16) as pool:
    rows = list(pool.map(one, range(0, nz, step)))
np.save(out, np.array(rows))
print(f"{fn}: {len(rows)} slices (step {step}) in {time.time() - t:.0f}s -> {out}", flush=True)
