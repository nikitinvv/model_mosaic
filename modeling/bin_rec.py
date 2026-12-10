#!/usr/bin/env python
"""Bin a reconstruction (model_big1x/rec.h5, chunks of one slice) by BxBxB
and save the result as one float32 tiff per binned slice.

Fast path: each worker reads the B slices of one output slice straight from
the file with pread (no h5py chunk reads) and bins them in numpy.  Run on the
machine that holds the disk (tomodata2 for /data2).  The last NZ % B slices
are dropped.

  python bin_rec.py REC.h5 OUTDIR --bin 8 --workers 16
"""
import argparse
import mmap
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np
import tifffile

G = {}


def init(path, shape, b):
    # O_DIRECT: ~25x faster than the page cache here (kswapd-bound);
    # chunk offsets and sizes are 4 KiB multiples, the mmap buffer is aligned
    G["fd"] = os.open(path, os.O_RDONLY | os.O_DIRECT)
    G["h5"] = h5py.File(path, "r")
    G["id"] = G["h5"]["exchange/data"].id
    G["shape"], G["b"] = shape, b
    _, ny, nx = shape
    G["mm"] = mmap.mmap(-1, ny * nx * 4)
    G["buf"] = np.frombuffer(G["mm"], np.float32).reshape(ny, nx)


def offset(z):
    ci = G["id"].get_chunk_info_by_coord((z, 0, 0))
    if ci.filter_mask or ci.byte_offset is None:
        raise IOError(f"slice {z}: filtered or not allocated")
    return ci.byte_offset


def one(args):
    j, outdir = args
    _, ny, nx = G["shape"]
    b, buf = G["b"], G["buf"]
    my, mx = ny // b, nx // b
    acc = np.zeros((my, mx), np.float32)
    mv = memoryview(G["mm"])
    piece = 64 << 20
    for z in range(j * b, (j + 1) * b):
        o = offset(z)
        pos = 0
        while pos < len(mv):                       # one slice, 64 MB reads
            got = os.preadv(G["fd"], [mv[pos:pos + piece]], o + pos)
            if got <= 0:
                raise IOError(f"short read at slice {z}")
            pos += got
        v = buf[:my * b, :mx * b]
        acc += v.reshape(my, b, mx * b).sum(1).reshape(my, mx, b).sum(2)
    acc *= 1.0 / b**3
    fn = f"{outdir}/rec_{j:05d}.tiff"
    tifffile.imwrite(fn + ".tmp", acc, photometric="minisblack")
    os.rename(fn + ".tmp", fn)                     # no partial tiffs on a kill
    return j


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rec")
    p.add_argument("outdir")
    p.add_argument("--bin", type=int, default=8)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    with h5py.File(a.rec, "r") as f:
        d = f["exchange/data"]
        shape = d.shape
        if d.dtype != np.float32 or d.compression or d.chunks[0] != 1 \
                or tuple(d.chunks[1:]) != tuple(shape[1:]):
            sys.exit(f"needs uncompressed float32 with one-slice chunks, got "
                     f"{d.dtype} {d.chunks} {d.compression}")
    os.makedirs(a.outdir, exist_ok=True)
    nout = shape[0] // a.bin
    todo = [j for j in range(nout)
            if not os.path.exists(f"{a.outdir}/rec_{j:05d}.tiff")]
    print(f"{a.rec} {shape} -> {a.outdir}: {nout} slices of "
          f"{shape[1] // a.bin} x {shape[2] // a.bin}, {len(todo)} to do, "
          f"{a.workers} workers", flush=True)
    t0, done = time.time(), 0
    slice_gb = shape[1] * shape[2] * 4 / 1e9
    with Pool(a.workers, init, (a.rec, shape, a.bin)) as pool:
        for _ in pool.imap_unordered(one, [(j, a.outdir) for j in todo]):
            done += 1
            if done % 50 == 0 or done == len(todo):
                dt = time.time() - t0
                rate = done * a.bin * slice_gb / dt
                eta = (len(todo) - done) * dt / done
                print(f"{done}/{len(todo)}  {rate:.1f} GB/s  "
                      f"elapsed {dt / 60:.1f} min  eta {eta / 60:.1f} min",
                      flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
