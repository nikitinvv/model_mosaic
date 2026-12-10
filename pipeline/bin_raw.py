#!/usr/bin/env python
"""2x2-binned copy of a raw 19-BM scan (exchange/data, data_dark, data_white; the rest of the file copied),
so that the tile pipeline runs on it unchanged.  Bad pixels (--mask, bool npy at full size) are left out of
each 2x2 mean.  Fast raw I/O (preadv/pwrite).   bin_raw.py IN.h5 OUT.h5 [--mask bad.npy] [--threads 32]
Output frames are uint16 (rounded mean).  Writes OUT.h5.part, renamed when finished."""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gio_h5  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("src")
p.add_argument("dst")
p.add_argument("--mask", default=None, help="bad pixels (True) at full resolution, npy")
p.add_argument("--threads", type=int, default=32)
p.add_argument("--batch", type=int, default=8, help="frames per task")
a = p.parse_args()
t0 = time.time()
part = a.dst + ".part"

with h5py.File(a.src, "r") as f:
    shapes = {k: f["exchange/" + k].shape for k in ("data", "data_dark", "data_white")}
    H, W = shapes["data"][1:]
    H2, W2 = H // 2, W // 2
    if os.path.exists(part):
        os.remove(part)
    with h5py.File(part, "w", libver="latest") as g:
        for grp in ("process", "measurement", "defaults"):
            if grp in f:
                f.copy(grp, g)
        ex = g.create_group("exchange")
        ex.create_dataset("theta", data=f["exchange/theta"][:])
        for k, s in shapes.items():
            dc = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dc.set_layout(h5py.h5d.CONTIGUOUS)
            dc.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dc.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            h5py.h5d.create(ex.id, k.encode(), h5py.h5t.STD_U16LE, h5py.h5s.create_simple((s[0], H2, W2)), dcpl=dc).close()
        ex["data"].attrs["binning"] = "2x2 mean of good pixels"
        ex["data"].attrs["source"] = os.path.basename(a.src)
print(f"{a.src}: frames {shapes['data'][0]} ({H}x{W}) -> ({H2}x{W2}), {shapes['data_dark'][0]} darks, {shapes['data_white'][0]} flats", flush=True)

good = np.ones((H, W), np.float32)
if a.mask:
    good = (~np.load(a.mask)).astype(np.float32)
cnt = sum(good[i::2, j::2] for i in (0, 1) for j in (0, 1))
print(f"bad pixels {int((good == 0).sum())}, blocks without a good pixel {int((cnt == 0).sum())}", flush=True)
gm = [[good[i::2, j::2] for j in (0, 1)] for i in (0, 1)]
inv = 1 / np.maximum(cnt, 1)
allbad = cnt == 0


def binned(x):
    """(n, H, W) uint16 -> (n, H2, W2) uint16"""
    s = np.zeros((x.shape[0], H2, W2), np.float32)
    s2 = np.zeros((x.shape[0], H2, W2), np.float32)
    for i in (0, 1):
        for j in (0, 1):
            v = x[:, i::2, j::2].astype(np.float32)
            s += v * gm[i][j]
            s2 += v
    r = s * inv
    if allbad.any():
        r = np.where(allbad, s2 / 4, r)
    return np.clip(np.rint(r), 0, 65535).astype(np.uint16)


pool = ThreadPoolExecutor(a.threads)
cp_ = ThreadPoolExecutor(a.threads)
fw = gio_h5.Writer(part)
for k, s in shapes.items():
    n = s[0]
    try:
        r = gio_h5.FrameRows(a.src, "exchange/" + k, pool)
    except SystemExit as e:
        if k == "data":
            raise
        print(f"  {k}: not stored ({e}); left empty", flush=True)     # e.g. the 1-frame dark placeholder
        continue
    off = gio_h5.layout(part, ["exchange/" + k])["exchange/" + k]["offset"]
    fb = H2 * W2 * 2

    def task(b0):
        fr = list(range(b0, min(b0 + a.batch, n)))
        out = binned(r.read(0, H, fr))
        fw.pwrite(off + b0 * fb, out.reshape(-1).view(np.uint8))
        return len(fr)
    done = 0
    for d in cp_.map(task, range(0, n, a.batch)):
        done += d
        if done % (a.batch * 100) < a.batch:
            print(f"  {k}: {done}/{n}  {time.time() - t0:.0f}s", flush=True)
    r.close()
fw.fsync()
fw.close()
os.rename(part, a.dst)
print(f"done {a.dst} in {time.time() - t0:.0f}s", flush=True)
