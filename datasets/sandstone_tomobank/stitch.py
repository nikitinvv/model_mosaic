#!/usr/bin/env python
"""Step 1: raw 360 deg scans of one series -> stitched, folded 180 deg
projections (stitched.h5), on one GPU.

The core is wider than the detector, so each height was scanned twice (inner
and outer column) with the rotation axis near the left edge of the inner
column.  Per block of output rows, for every scan covering it:

  1. dezinger   median over (angles, columns), replace outliers (> threshold)
  2. dark/flat  flat for projection i = (1-v) F0 + v F1, v = i/(NT-1):
                F0 = this scan's flats (taken before it), F1 = the next
                scan's flats (taken right after it); the flat signal is
                divided by the column's bright ratio (flat / projection
                exposure)
  3. rings      wavelet-Fourier stripe removal (tomocupy remove_stripe_fw)
  4. stitch     tiles blended with a 9th-order smootherstep across each
                vertical and horizontal overlap
  5. fold       360 -> 180 deg about the rotation axis: projection theta and
                the mirrored projection theta+180 make one projection of
                twice the width, blended across their overlap

Output: OUT/stitched.h5, exchange/data (N_HALF, NZ, N) float32 transmission,
exchange/theta, attr real_rows.  Rerunning continues where it stopped.

  python stitch.py --series full --raw-dir RAW --out OUT --bin 4
"""
import argparse
import json
import os
import time

import cupy as cp
import h5py
import numpy as np
from cupyx.scipy import ndimage

import params

from tomocupy.processing import remove_stripe   # wavelet-Fourier ring removal


def smootherstep(t):
    t = np.clip(t, 0, 1)
    return t**5 * (126 - 420 * t + 540 * t**2 - 315 * t**3 + 70 * t**4)


def blend_weights(starts, H, m):
    """weights along one axis per tile start, smootherstep across overlaps,
    summing to 1; returns ({start: weights}, total length)"""
    Z = starts[-1] + H
    w = {}
    for p in starts:
        x = np.arange(p, p + H, dtype=np.float64)
        wp = np.ones(H)
        for q in starts:
            if q < p < q + H:                     # neighbour above/left: rise
                a, b = p + m, q + H - m
                wp = np.minimum(wp, smootherstep((x - a) / max(b - a, 1)))
            elif p < q < p + H:                   # neighbour below/right: fall
                a, b = q + m, p + H - m
                wp = np.minimum(wp, smootherstep((b - x) / max(b - a, 1)))
        w[p] = wp
    tot = np.zeros(Z)
    for p in starts:
        tot[p:p + H] += w[p]
    return {p: (w[p] / tot[p:p + H]).astype(np.float32) for p in starts}, Z


def fold_setup(center, Wv):
    """geometry and weights of the 360 -> 180 fold (tomocupy convention)"""
    c = int(center)
    left = c < Wv // 2
    if left:
        c -= 1                                    # tomocupy mirrors column c - 1
    half = max(c, Wv - c)
    N, x0d, x0m = 2 * half, half - c, half + c - (Wv - 1)
    X = np.arange(N)
    cov_d = (X >= x0d) & (X < x0d + Wv)
    cov_m = (X >= x0m) & (X < x0m + Wv)
    wd, wm = cov_d.astype(np.float32), cov_m.astype(np.float32)
    both = cov_d & cov_m
    lo, hi = X[both][0], X[both][-1] + 1
    s = smootherstep((X[both] - lo + 0.5) / (hi - lo)).astype(np.float32)
    wd[both] = s if x0d > x0m else 1 - s
    wm[both] = 1 - wd[both]
    covered = cov_d | cov_m
    cidx = np.flatnonzero(covered)
    j = np.searchsorted(cidx, X)
    r = cidx[np.clip(j, 0, len(cidx) - 1)]
    l = cidx[np.clip(j - 1, 0, len(cidx) - 1)]
    nearest = np.where(np.abs(l - X) < np.abs(r - X), l, r)
    return dict(left=left, N=N, x0d=x0d, x0m=x0m, wd=wd, wm=wm,
                uncov=np.flatnonzero(~covered), nearest=nearest[~covered])


def dezinger(x, w, thr):
    if w > 0:
        f = ndimage.median_filter(x, (w, 1, w))
        x[:] = cp.where((x > f) & (x - f > thr), f, x)
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--series", choices=list(params.SERIES), required=True)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--bin", type=int, default=1, choices=(1, 2, 4),
                   help="use the raw files binned b x b (NAME_binbxb.h5)")
    p.add_argument("--rows", type=int, nargs=2, default=None, help="stitched rows [R0, R1) only (tests)")
    p.add_argument("--zc", type=int, default=16, help="output rows per block (= chunk rows)")
    p.add_argument("--gpu-rows", type=int, default=0, help="rows per GPU pass (0 = from GPU memory)")
    a = p.parse_args()
    g = params.geometry(a.series, a.bin)
    sfx = "" if a.bin == 1 else f"_bin{a.bin}x{a.bin}"
    scans = sorted(g["tiles"])
    files = {s: f"{a.raw_dir}/{g['prefix']}{s:03d}{sfx}.h5" for s in scans}
    with h5py.File(files[scans[0]], "r") as f:
        NT, H, W = f["exchange/data"].shape
        theta = f["exchange/theta"][:].astype(np.float64)
    if not np.any(theta):
        theta = np.linspace(*params.THETA, NT)
    rows = sorted({r for r, _ in g["tiles"].values()})
    cols = sorted({c for _, c in g["tiles"].values()})
    wz, Z = blend_weights(rows, H, g["margin"])
    wx, Wv = blend_weights(cols, W, g["margin"])
    R0, R1 = a.rows or (0, Z)
    ZO = -(-(R1 - R0) // a.zc) * a.zc
    i180 = int(np.argmin(np.abs(theta - theta[0] - 180)))
    NH = min(i180, NT - i180)                     # directions with a 180 deg partner
    fd = fold_setup(g["center"], Wv)
    N = fd["N"]
    CT = max(1, min(32, int(4e9 // (ZO * N * 4))))   # angles per chunk (Paganin batch)
    out = f"{a.out}/stitched.h5"
    state = f"{a.out}/stitched.done.json"
    os.makedirs(a.out, exist_ok=True)
    print(f"{a.series} bin {a.bin}: {len(scans)} scans {H}x{W}, {NT} angles; stitched {Z} x {Wv}, "
          f"rows [{R0},{R1}); fold N={N}; out ({NH}, {ZO}, {N}) = {NH * ZO * N * 4 / 1e12:.2f} TB", flush=True)
    if not os.path.exists(out):
        with h5py.File(out, "w") as f:
            d = f.create_dataset("exchange/data", (NH, ZO, N), "f4", chunks=(CT, a.zc, N))
            f.create_dataset("exchange/theta", data=theta[:NH].astype(np.float32))
            d.attrs.update(real_rows=R1 - R0, rows=(R0, R1), axis_column=N // 2, series=a.series,
                           binning=a.bin, pixel=g["pixel"], center=g["center"],
                           content="dark/flat + rings, stitched and folded transmission")
        json.dump([], open(state, "w"))
    done = set(json.load(open(state)))

    fl = {s: h5py.File(files[s], "r") for s in scans}
    nxt = {s: fl.get(s + 1) for s in scans}       # next scan's flats close this scan
    v = cp.linspace(0, 1, NT, dtype=cp.float32)[:, None, None]
    wd, wm = cp.asarray(fd["wd"]), cp.asarray(fd["wm"])
    sl = lambda x0: (slice(max(x0, 0), min(x0 + Wv, N)), slice(max(x0, 0) - x0, min(x0 + Wv, N) - x0))
    dst_d, src_d = sl(fd["x0d"])
    dst_m, src_m = sl(fd["x0m"])
    uncov, near = cp.asarray(fd["uncov"]), cp.asarray(fd["nearest"])
    free = cp.cuda.Device().mem_info[0]
    gr_rows = a.gpu_rows or max(1, min(a.zc, int(free * 0.12 // (NT * Wv * 4))))
    while a.zc % gr_rows:
        gr_rows -= 1
    t0 = time.time()
    with h5py.File(out, "r+") as fo:
        dout = fo["exchange/data"]
        for z0 in range(0, ZO, a.zc):
            if z0 in done:
                continue
            s0, s1 = R0 + z0, min(R0 + z0 + a.zc, R1)
            slab = np.empty((NH, a.zc, N), np.float32)
            for g0 in range(s0, s0 + a.zc, gr_rows):
                g1, ge = g0 + gr_rows, min(g0 + gr_rows, s1)
                res = cp.ones((NH, gr_rows, N), cp.float32)
                if g0 < ge:
                    acc = cp.zeros((NT, ge - g0, Wv), cp.float32)
                    for s in scans:
                        r, c = g["tiles"][s]
                        a0, a1 = max(g0, r), min(ge, r + H)
                        if a0 >= a1:
                            continue
                        q0, q1 = a0 - r, a1 - r                       # detector rows
                        rd = lambda f_, key, n=None: cp.asarray(
                            f_[key][:n, q0:q1, :] if n else f_[key][:, q0:q1, :], cp.float32)
                        dk = dezinger(rd(fl[s], "exchange/data_dark"), params.DEZINGER, params.DEZINGER_THRESHOLD).mean(0)
                        f0 = dezinger(rd(fl[s], "exchange/data_white"), params.DEZINGER, params.DEZINGER_THRESHOLD).mean(0)
                        f1 = (dezinger(rd(nxt[s], "exchange/data_white", 20), params.DEZINGER,
                                       params.DEZINGER_THRESHOLD).mean(0) if nxt[s] is not None else f0)
                        d = dezinger(rd(fl[s], "exchange/data"), params.DEZINGER, params.DEZINGER_THRESHOLD)
                        flat = ((1 - v) * f0 + v * f1) * cp.float32(1 + 1e-5) - dk
                        flat /= cp.float32(g["bright"][s])
                        d -= dk
                        d /= flat
                        del flat
                        d = remove_stripe.remove_stripe_fw(d, **params.FW)
                        acc[:, a0 - g0:a1 - g0, c:c + W] += d * (
                            cp.asarray(wz[r][q0:q1])[None, :, None] * cp.asarray(wx[c])[None, None, :])
                        del d
                    if fd["left"]:                                    # tomocupy orientation
                        pd, pm = acc[i180:i180 + NH], acc[:NH, :, ::-1]
                    else:
                        pd, pm = acc[:NH], acc[i180:i180 + NH, :, ::-1]
                    o = cp.zeros((NH, ge - g0, N), cp.float32)
                    o[:, :, dst_d] += pd[:, :, src_d] * wd[dst_d]
                    o[:, :, dst_m] += pm[:, :, src_m] * wm[dst_m]
                    if len(uncov):
                        o[:, :, uncov] = o[:, :, near]
                    res[:, :ge - g0] = o
                    del acc, pd, pm, o
                slab[:, g0 - s0:g1 - s0] = res.get()
                del res
                cp.get_default_memory_pool().free_all_blocks()
            if s1 - s0 < a.zc:                     # pad: repeat the last real row
                slab[:, s1 - s0:] = slab[:, s1 - s0 - 1:s1 - s0]
            dout[:, z0:z0 + a.zc, :] = slab
            done.add(z0)
            json.dump(sorted(done), open(state, "w"))
            k = len(done)
            dt = time.time() - t0
            print(f"  rows [{s0},{s1})  {k}/{ZO // a.zc} blocks  {dt / 60:.1f} min", flush=True)
    os.remove(state)
    print(f"done -> {out}", flush=True)


if __name__ == "__main__":
    main()
