#!/usr/bin/env python
"""Bin slices [z0, z1) of a rec.h5 (one chunk per slice, uncompressed float32)
by B in z, y, x into one .npy.  Run where the file is local (tomodata2 for
/data2, tomdet/tomo4 for /gdata).  O_DIRECT reads, one worker per output slice.
  python bin_range.py REC.h5 OUT.npy Z0 Z1 [--bin 8] [--workers 16]"""
import argparse
import mmap
import os
import time
from multiprocessing import Pool

import h5py
import numpy as np

G = {}


def init(path, b):
    G["h5"] = h5py.File(path, "r")
    d = G["h5"]["exchange/data"]
    G["id"], G["shape"], G["b"] = d.id, d.shape, b
    _, ny, nx = d.shape
    try:
        G["fd"] = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        G["fd"] = os.open(path, os.O_RDONLY)
    G["S"] = ny * nx * 4
    G["mm"] = mmap.mmap(-1, G["S"] + 8192)          # O_DIRECT: whole 4 KiB blocks
    G["buf"] = np.frombuffer(G["mm"], np.float32, ny * nx).reshape(ny, nx)


def one(z0):
    b, (_, ny, nx) = G["b"], G["shape"]
    my, mx = ny // b, nx // b
    acc = np.zeros((my, mx), np.float32)
    mv = memoryview(G["mm"])
    for z in range(z0, z0 + b):
        o = G["id"].get_chunk_info_by_coord((z, 0, 0)).byte_offset
        S, pos = G["S"], 0
        want = S + (-S) % 4096
        while pos < S:
            r = os.preadv(G["fd"], [mv[pos:min(pos + (64 << 20), want)]], o + pos)
            if r <= 0:
                raise IOError(f"short read at slice {z}")
            pos += r
        v = G["buf"][:my * b, :mx * b]
        acc += v.reshape(my, b, mx * b).sum(1).reshape(my, mx, b).sum(2)
    return z0, acc / b**3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("rec"); p.add_argument("out")
    p.add_argument("z0", type=int); p.add_argument("z1", type=int)
    p.add_argument("--bin", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    with h5py.File(a.rec, "r") as f:
        shape = f["exchange/data"].shape
    z1 = min(a.z1, shape[0])
    starts = list(range(a.z0, z1 - a.bin + 1, a.bin))
    out = np.zeros((len(starts), shape[1] // a.bin, shape[2] // a.bin), np.float32)
    t0 = time.time()
    with Pool(a.workers, init, (a.rec, a.bin)) as pool:
        for z, acc in pool.imap_unordered(one, starts):
            out[(z - a.z0) // a.bin] = acc
    np.save(a.out, out)
    print(f"{a.rec} [{a.z0},{z1}) bin {a.bin} -> {a.out} {out.shape} in {time.time() - t0:.0f}s",
          flush=True)


if __name__ == "__main__":
    main()
