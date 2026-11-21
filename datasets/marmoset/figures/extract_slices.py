#!/usr/bin/env python
"""Extract slices from rec.h5 once, for fast figure redraws.

One pass over all XY slices (split over MPI ranks) saves into OUT:
  xy_z{z}.npy    horizontal slices at --z
  xz_y{y}.npy    vertical slices (rows y) at --y, shape (NZ, N)
  yz_x{x}.npy    vertical slices (columns x) at --x, shape (NZ, N)
  vol_bin8.npy   the whole volume binned 8x8x8, float16

    mpirun -H tomo5:6,tomo4:4,tomo3:3,tomo2:3 -n 16 python extract_slices.py \
        --rec .../rec.h5 --out .../figure/slices --z 2810 6401 --y 6144 --x 6144
"""
import argparse
import os
import time

import h5py
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank, size = comm.rank, comm.size

p = argparse.ArgumentParser()
p.add_argument("--rec", required=True)
p.add_argument("--out", required=True)
p.add_argument("--z", type=int, nargs="+", default=[])
p.add_argument("--y", type=int, nargs="+", default=[])
p.add_argument("--x", type=int, nargs="+", default=[])
a = p.parse_args()

f = h5py.File(a.rec, "r")
d = f["exchange/data"]
NZ, N, _ = d.shape
B = 8
NB = NZ // B                       # binned slices (the last partial block dropped)
NN = N // B
if rank == 0:
    os.makedirs(a.out, exist_ok=True)
comm.Barrier()

# contiguous blocks of 8 slices per rank, so each rank bins its own
blocks = np.array_split(np.arange(NB), size)[rank]
z0, z1 = (blocks[0] * B, (blocks[-1] + 1) * B) if len(blocks) else (0, 0)
if rank == size - 1:
    z1 = NZ                        # the leftover slices still give xz/yz rows
xz = np.zeros((z1 - z0, len(a.y), N), np.float32)
yz = np.zeros((z1 - z0, len(a.x), N), np.float32)
vol = np.zeros((len(blocks), NN, NN), np.float32)
s = np.empty((N, N), np.float32)
t0 = time.time()
for z in range(z0, z1):
    d.read_direct(s, source_sel=np.s_[z])
    for k, y in enumerate(a.y):
        xz[z - z0, k] = s[y]
    for k, x in enumerate(a.x):
        yz[z - z0, k] = s[:, x]
    if z in a.z:
        np.save(f"{a.out}/xy_z{z}.npy", s)
    b = (z - z0) // B
    if b < len(blocks):
        vol[b] += s[:NN * B, :NN * B].reshape(NN, B, NN, B).mean((1, 3)) / B
    if (z - z0) % 200 == 0:
        print(f"[rank {rank}] {z - z0}/{z1 - z0}  {time.time() - t0:.0f}s", flush=True)

np.save(f"{a.out}/part_{rank:03d}.npy", vol.astype(np.float16))
np.save(f"{a.out}/xz_part_{rank:03d}.npy", xz)
np.save(f"{a.out}/yz_part_{rank:03d}.npy", yz)
comm.Barrier()

if rank == 0:                      # merge the parts
    vols, xzs, yzs = [], [], []
    for r in range(size):
        vols.append(np.load(f"{a.out}/part_{r:03d}.npy"))
        xzs.append(np.load(f"{a.out}/xz_part_{r:03d}.npy"))
        yzs.append(np.load(f"{a.out}/yz_part_{r:03d}.npy"))
    np.save(f"{a.out}/vol_bin8.npy", np.concatenate(vols))
    xzs, yzs = np.concatenate(xzs), np.concatenate(yzs)
    for k, y in enumerate(a.y):
        np.save(f"{a.out}/xz_y{y}.npy", xzs[:, k])
    for k, x in enumerate(a.x):
        np.save(f"{a.out}/yz_x{x}.npy", yzs[:, k])
    for r in range(size):
        for n in ("part", "xz_part", "yz_part"):
            os.remove(f"{a.out}/{n}_{r:03d}.npy")
    print(f"done: {a.out}  ({time.time() - t0:.0f}s)", flush=True)
