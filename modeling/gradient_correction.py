#!/usr/bin/env python
"""Remove a slow brightness gradient from rec.h5, in place.

The gradient is a smooth gain G(x, y), the same for every slice:
    log G = sum of r^(m+2j) cos(m theta), r^(m+2j) sin(m theta), m >= 1, m+2j <= D
(direction-dependent terms only, so the radial profile is left alone),
r in units of the circle radius N/2, G = 1 at its brightest point inside
the circle and kept at its circle-edge value outside.  slice -> slice / G.

  fit     python gradient_correction.py --path OUT --fit 14100 --degree 3
          fits G on a slice without sample -> OUT/model_big1x/gradient.json
  apply   python gradient_correction.py --path OUT --apply --rank i --size n
          (any number of processes on any machines; each takes a contiguous
          part of the slices; finished slices are listed in
          OUT/model_big1x/gradient_done/, so a restart never applies G twice)
  finish  python gradient_correction.py --path OUT --finish
          checks every slice is done, stores G in rec.h5's attributes
"""
import argparse
import glob
import json
import mmap
import os
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np


def terms(D, r, th):
    t = []
    for m in range(1, D + 1):
        for j in range(0, (D - m) // 2 + 1):
            t += [r**(m + 2 * j) * np.cos(m * th), r**(m + 2 * j) * np.sin(m * th)]
    return t


def log_gain(g, X, Y):
    """log G (before normalisation) at points X, Y (units of N/2)"""
    r = np.minimum(np.hypot(X, Y), 1.0)          # outside the circle: edge value
    th = np.arctan2(Y, X)
    return sum(p * t for p, t in zip(g["coef"], terms(g["degree"], r, th)))


def fit(a, rec, out):
    b = 8
    if a.binned:                                     # the slice already binned by 8
        s = np.load(a.binned).astype(np.float64)
        N = s.shape[0] * b
    else:
        d = h5py.File(rec, "r")["exchange/data"]
        N = d.shape[1]
        s = d[a.fit].astype(np.float64).reshape(N // b, b, N // b, b).mean((1, 3))
    n = s.shape[0]
    c = n / 2 - 0.5                                  # = (N-1)/2 in full pixels
    yy, xx = np.mgrid[:n, :n]
    X, Y = (xx - c) * b / (N / 2), (yy - c) * b / (N / 2)
    r, th = np.hypot(X, Y), np.arctan2(Y, X)
    radial = [np.ones_like(r)] + [r**k for k in range(1, 7)]
    an = terms(a.degree, r, th)
    full = np.stack(radial + an, 0)
    L = np.log(np.clip(s, 1e-7, None))
    use = (r < a.rmax) & (s > 1e-6)
    m = use
    for _ in range(6):                               # robust: drop outliers
        p, *_ = np.linalg.lstsq(full[:, m].T, L[m], rcond=None)
        res = L - np.tensordot(p, full, 1)
        mad = np.median(np.abs(res[m]))
        m = use & (np.abs(res) < 3 * mad / 0.6745)
    g = dict(degree=a.degree, coef=[float(v) for v in p[len(radial):]],
             fit_slice=a.fit, N=N)
    lg = log_gain(g, X, Y)
    g["log_max"] = float(lg[r <= 1].max())           # G = 1 at the brightest point
    G = np.exp(lg - g["log_max"])
    json.dump(g, open(out, "w"), indent=1)
    print(f"degree {a.degree}: residual {mad * 100:.3f}%, G inside circle "
          f"{G[r <= 1].min():.3f}..1 -> {out}")


def apply(a, rec, gfile, ddir):
    g = json.load(open(gfile))
    with h5py.File(rec, "r") as f:
        d = f["exchange/data"]
        NZ, N, _ = d.shape
        if "gradient_correction" in d.attrs:
            raise SystemExit("rec.h5 already corrected")
        mine = np.array_split(np.arange(NZ), a.size)[a.rank]
        off = {int(z): d.id.get_chunk_info_by_coord((int(z), 0, 0)).byte_offset
               for z in mine}
    done = set()
    for fn in glob.glob(f"{ddir}/rank*.txt"):
        done |= {int(v) for v in open(fn).read().split()}
    todo = [z for z in mine if int(z) not in done]
    # 1/G at full size, float32, built in row blocks
    inv = np.empty((N, N), np.float32)
    c = (N - 1) / 2
    x = (np.arange(N) - c) / (N / 2)
    for y0 in range(0, N, 512):
        Y, X = np.meshgrid(x[y0:y0 + 512], x, indexing="ij")
        inv[y0:y0 + 512] = np.exp(g["log_max"] - log_gain(g, X, Y))
    # direct I/O (no page cache): page-aligned buffer, slices are 4 KiB aligned
    nbytes = N * N * 4
    mm = mmap.mmap(-1, nbytes)
    buf = np.frombuffer(mm, np.float32).reshape(N, N)
    mv = memoryview(mm)
    fd = os.open(rec, os.O_RDWR | os.O_DIRECT)
    parts = [(k * nbytes // 8 // 4096 * 4096, (k + 1) * nbytes // 8 // 4096 * 4096)
             for k in range(8)]
    parts[-1] = (parts[-1][0], nbytes)
    pool = ThreadPoolExecutor(8)

    def io(fn, pos):                  # 8 parts of the slice in parallel
        def one(p):
            lo, hi = p
            done_ = lo
            while done_ < hi:
                done_ += fn(fd, mv[done_:hi], pos + done_)
        list(pool.map(one, parts))

    rd = lambda fd_, m, p: os.preadv(fd_, [m], p)
    log = open(f"{ddir}/rank{a.rank:03d}.txt", "a")
    t0 = time.time()
    print(f"[rank {a.rank}] slices {mine[0]}..{mine[-1]}: {len(todo)} to do", flush=True)
    for i, z in enumerate(todo):
        pos = off[int(z)]
        io(rd, pos)
        buf *= inv
        io(os.pwrite, pos)
        log.write(f"{z}\n")
        log.flush()
        if i % 20 == 0:
            print(f"[rank {a.rank}] {i + 1}/{len(todo)}  {time.time() - t0:.0f}s", flush=True)
    os.close(fd)
    print(f"[rank {a.rank}] done {len(todo)} slices in {time.time() - t0:.0f}s", flush=True)


def finish(rec, gfile, ddir):
    g = json.load(open(gfile))
    done = set()
    for fn in glob.glob(f"{ddir}/rank*.txt"):
        done |= {int(v) for v in open(fn).read().split()}
    with h5py.File(rec, "r+") as f:
        d = f["exchange/data"]
        miss = sorted(set(range(d.shape[0])) - done)
        if miss:
            raise SystemExit(f"{len(miss)} slices not done, e.g. {miss[:5]}")
        d.attrs["gradient_correction"] = json.dumps(g)
    print("all slices corrected; G stored in rec.h5 attribute gradient_correction")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--path", required=True)
    p.add_argument("--fit", type=int, help="slice without sample to fit G on")
    p.add_argument("--binned", help="the --fit slice already binned by 8 (.npy)")
    p.add_argument("--degree", type=int, default=3)
    p.add_argument("--rmax", type=float, default=0.78, help="fit inside this radius (of N/2)")
    p.add_argument("--apply", action="store_true")
    p.add_argument("--finish", action="store_true")
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--size", type=int, default=1)
    a = p.parse_args()
    mb = f"{a.path}/model_big1x"
    rec, gfile, ddir = f"{mb}/rec.h5", f"{mb}/gradient.json", f"{mb}/gradient_done"
    if a.fit is not None:
        fit(a, rec, gfile)
    elif a.apply:
        os.makedirs(ddir, exist_ok=True)
        apply(a, rec, gfile, ddir)
    elif a.finish:
        finish(rec, gfile, ddir)


if __name__ == "__main__":
    main()
