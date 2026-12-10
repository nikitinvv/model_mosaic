#!/usr/bin/env python
"""Pull orthogonal slices out of rec.h5 (NZ, N, N), one (1, N, N) chunk per
slice, with preads at the chunk offsets.

    python fetch_slices.py REC.h5 OUTDIR --z 4600 --y 2560 --x 2700 [--sx-step 4]
    python fetch_slices.py REC.h5 OUTDIR --x 2700 --x-roi Z0 Z1 Y0 Y1

axial (fixed z) and coronal (fixed y) are read at full resolution; the
sagittal (fixed x) costs one 4 KiB page per (z, y), so it is read every
--sx-step in z and y, or at full resolution inside --x-roi.
"""
import argparse, os
from concurrent.futures import ThreadPoolExecutor
import h5py, numpy as np

p = argparse.ArgumentParser()
p.add_argument("rec"); p.add_argument("out")
p.add_argument("--z", type=int); p.add_argument("--y", type=int); p.add_argument("--x", type=int)
p.add_argument("--sx-step", type=int, default=4)
p.add_argument("--x-roi", type=int, nargs=4, default=None)
p.add_argument("--threads", type=int, default=64)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
with h5py.File(a.rec, "r") as f:
    d = f["exchange/data"]; NZ, N, _ = d.shape
    off = np.zeros(NZ, np.int64)
    for i in range(d.id.get_num_chunks()):
        ci = d.id.get_chunk_info(i); off[ci.chunk_offset[0]] = ci.byte_offset
fd = os.open(a.rec, os.O_RDONLY); pool = ThreadPoolExecutor(a.threads)
row = N * 4

def pread(n, o):
    b = bytearray(n); mv = memoryview(b); got = 0
    while got < n:
        got += os.preadv(fd, [mv[got:]], o + got)
    return np.frombuffer(b, np.float32)

if a.z is not None:
    np.save(f"{a.out}/axial_z{a.z}.npy", pread(N * row, off[a.z]).reshape(N, N)); print("axial done")
if a.y is not None:
    cor = np.stack(list(pool.map(lambda z: pread(row, off[z] + a.y * row), range(NZ))))
    np.save(f"{a.out}/coronal_y{a.y}.npy", cor); print("coronal done", cor.shape)
if a.x is not None:
    if a.x_roi:
        z0, z1, y0, y1 = a.x_roi; zs, ys = range(z0, z1), range(y0, y1); tag = f"_roi{z0}_{z1}_{y0}_{y1}"
    else:
        s = a.sx_step; zs, ys = range(0, NZ, s), range(0, N, s); tag = f"_step{s}"
    def one(z):
        return np.array([pread(4, off[z] + y * row + a.x * 4)[0] for y in ys], np.float32)
    sag = np.stack(list(pool.map(one, zs)))
    np.save(f"{a.out}/sagittal_x{a.x}{tag}.npy", sag); print("sagittal done", sag.shape)
