#!/usr/bin/env python
"""Split a volume h5 (exchange/data, one chunk per slice) into standalone part
files of whole slices, for download.  Each part: exchange/data with its slices,
the original attrs, plus part, nparts, z_start, z_end (exclusive), full_shape.

  python splitvol.py init SRC.h5 SLICES_PER_PART        (one node: create parts)
  python splitvol.py run  SRC.h5 SLICES_PER_PART K N W  (every node: copy its slices)
"""
import mmap
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np


def parts(nz, spp):
    return [(z0, min(z0 + spp, nz)) for z0 in range(0, nz, spp)]


def pname(src, i, n, z0, z1):
    root = os.path.splitext(src)[0]
    w = len(str(n))
    return f"{root}_part{i + 1:0{w}d}_z{z0:05d}-{z1 - 1:05d}.h5"


def init(src, spp):
    with h5py.File(src, "r") as f:
        d = f["exchange/data"]
        nz, ny, nx = d.shape
        dt, attrs = d.dtype, dict(d.attrs)
    P = parts(nz, spp)
    for i, (z0, z1) in enumerate(P):
        fn = pname(src, i, len(P), z0, z1)
        with h5py.File(fn, "w", alignment_threshold=1, alignment_interval=4096, libver="latest") as f:
            g = f.create_group("exchange")
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_chunk((1, ny, nx))
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            dsid = h5py.h5d.create(g.id, b"data", h5py.h5t.py_create(dt),
                                   h5py.h5s.create_simple((z1 - z0, ny, nx)), dcpl=dcpl)
            ds = h5py.Dataset(dsid)
            for k, v in attrs.items():
                ds.attrs[k] = v
            ds.attrs.update(part=i + 1, nparts=len(P), z_start=z0, z_end=z1,
                            full_shape=(nz, ny, nx), source=os.path.basename(src),
                            part_description=f"slices [{z0}, {z1}) of {os.path.basename(src)}")
    print(f"created {len(P)} parts of {spp} slices for {src}", flush=True)


G = {}


def winit(src, spp):
    with h5py.File(src, "r") as f:
        d = f["exchange/data"]
        G["nz"], ny, nx = d.shape
        G["S"] = ny * nx * d.dtype.itemsize
        G["soff"] = np.array([d.id.get_chunk_info_by_coord((z, 0, 0)).byte_offset
                              for z in range(G["nz"])], np.int64)
    G["fi"] = os.open(src, os.O_RDONLY | os.O_DIRECT)
    G["P"] = parts(G["nz"], spp)
    G["src"], G["parts"] = src, {}
    G["mm"] = mmap.mmap(-1, G["S"] + 8192)


def part_of(i):
    if i not in G["parts"]:
        z0, z1 = G["P"][i]
        fn = pname(G["src"], i, len(G["P"]), z0, z1)
        with h5py.File(fn, "r") as f:
            did = f["exchange/data"].id
            off = [did.get_chunk_info_by_coord((k, 0, 0)).byte_offset for k in range(z1 - z0)]
        G["parts"][i] = (os.open(fn, os.O_WRONLY), off, z0)
    return G["parts"][i]


def one(z):
    S, mv = G["S"], memoryview(G["mm"])
    want, got, o = S + (-S) % 4096, 0, int(G["soff"][z])
    while got < S:
        r = os.preadv(G["fi"], [mv[got:min(got + (64 << 20), want)]], o + got)
        if r <= 0:
            raise IOError(f"short read slice {z}")
        got += r
    i = next(k for k, (a, b) in enumerate(G["P"]) if a <= z < b)
    fo, off, z0 = part_of(i)
    put, o = 0, off[z - z0]
    while put < S:
        put += os.pwrite(fo, mv[put:S], o + put)
    return S


def run(src, spp, K, N, W):
    with h5py.File(src, "r") as f:
        nz = f["exchange/data"].shape[0]
    zs = list(range(K, nz, N))
    t0, done = time.time(), 0
    with Pool(W, winit, (src, spp)) as pool:
        for i, nb in enumerate(pool.imap_unordered(one, zs, chunksize=4), 1):
            done += nb
            if i % 1000 == 0 or i == len(zs):
                dt = time.time() - t0
                print(f"node {K}: {i}/{len(zs)} slices, {done / dt / 1e9:.2f} GB/s, "
                      f"eta {(len(zs) - i) * dt / i / 60:.0f} min", flush=True)
    print(f"node {K}: split done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "init":
        init(sys.argv[2], int(sys.argv[3]))
    else:
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]))
