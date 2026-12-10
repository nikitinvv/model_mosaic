#!/usr/bin/env python
"""Step 4: join the reconstructions of the two series (full on top, full2
below) into one volume, rec12.h5.

Between the series the sample stage was moved; the last height of full and
the first height of full2 image the same region.

  register  3D shift of full2 relative to full, by phase correlation of the
            overlap (downsampled, then sub-voxel on blocks; the spread over
            blocks shows any tilt).  full2[z, y, x] ~ full[z + dz, y + dy, x + dx]
  build     rec12: each source masked to its reconstruction circle and
            normalised per slice to a common mean / contrast (removes
            brightness bands along the height); full above the blend band,
            full2 below, a linear blend in between

  python join.py register --full OUT_full/rec.h5 --full2 OUT_full2/rec.h5
  python join.py build    --full ... --full2 ... --out OUT/rec12.h5 [--shift dz dy dx]
"""
import argparse
import time

import h5py
import numpy as np

import params


def window(shape):
    w = np.ones(shape, np.float32)
    for ax, n in enumerate(shape):
        w *= np.hanning(n).astype(np.float32).reshape([-1 if i == ax else 1 for i in range(len(shape))])
    return w


def norm(v):
    v = v - v.mean()
    return v / (v.std() + 1e-12)


def phase_corr(a, b):
    """integer shift s with b(x) ~ a(x + s), peak height, and sub-voxel correction"""
    r = np.fft.rfftn(b) * np.conj(np.fft.rfftn(a))
    c = np.fft.irfftn(r / (np.abs(r) + 1e-12), s=a.shape, axes=range(a.ndim))
    i = np.unravel_index(np.argmax(c), c.shape)
    s = np.array([-(ii if ii <= n // 2 else ii - n) for ii, n in zip(i, c.shape)], float)
    sub = []
    for ax in range(c.ndim):
        idx = list(i)
        idx[ax] = (i[ax] - 1) % c.shape[ax]; ym = c[tuple(idx)]
        idx[ax] = (i[ax] + 1) % c.shape[ax]; yp = c[tuple(idx)]
        den = ym - 2 * c[i] + yp
        sub.append(-0.5 * (ym - yp) / den if den else 0.0)
    return s, float(c[i]), np.array(sub)


def read_binned(d, z0, z1, b):
    """mean over b x b x b of slices [z0, z1)"""
    nz, ny, nx = (z1 - z0) // b, d.shape[1] // b, d.shape[2] // b
    out = np.empty((nz, ny, nx), np.float32)
    for k in range(nz):
        s = d[z0 + k * b:z0 + (k + 1) * b, :ny * b, :nx * b].astype(np.float32).mean(0)
        out[k] = s.reshape(ny, b, nx, b).mean((1, 3))
    return out


def register(a):
    A = h5py.File(a.full, "r")["exchange/data"]
    B = h5py.File(a.full2, "r")["exchange/data"]
    b = int(A.attrs.get("binning", 1))
    rb = max(1, A.shape[1] // 2600)               # registration binning (~2600 px wide)
    guess = np.array(params.JOIN_SHIFT, float) / b
    ov = int(A.shape[0] - guess[0])               # expected overlap (slices)
    za0 = A.shape[0] - int(1.15 * ov)             # a bit more than the overlap
    print(f"binning {b}; registration at {rb}x on A[{za0}:] and B[:{int(1.15 * ov)}]", flush=True)
    Ab = read_binned(A, za0, A.shape[0], rb)
    Bb = read_binned(B, 0, int(1.15 * ov), rb)
    sh = tuple(max(x, y) for x, y in zip(Ab.shape, Bb.shape))
    pa, pb = np.zeros(sh, np.float32), np.zeros(sh, np.float32)
    pa[tuple(slice(0, n) for n in Ab.shape)] = norm(Ab) * window(Ab.shape)
    pb[tuple(slice(0, n) for n in Bb.shape)] = norm(Bb) * window(Bb.shape)
    s, h, _ = phase_corr(pa, pb)
    print(f"coarse shift (x{rb}): {s}, peak {h:.3f}", flush=True)
    # sub-voxel on blocks of the overlap
    sl_a, sl_b = [], []
    for d_, na, nb in zip(s.astype(int), Ab.shape, Bb.shape):
        lo, hi = max(0, -d_), min(nb, na - d_)
        sl_b.append(slice(lo, hi)); sl_a.append(slice(lo + d_, hi + d_))
    Ao, Bo = Ab[tuple(sl_a)], Bb[tuple(sl_b)]
    nz, ny, nx = Bo.shape
    res = []
    for y0 in (0, ny // 3, 2 * ny // 3):
        for x0 in (0, nx // 3, 2 * nx // 3):
            blk = np.s_[:, y0:y0 + ny // 3, x0:x0 + nx // 3]
            w = window(Ao[blk].shape)
            ds, hh, sub = phase_corr(norm(Ao[blk]) * w, norm(Bo[blk]) * w)
            res.append(np.r_[s + ds + sub, hh])
    res = np.array(res)
    good = res[res[:, 3] > 0.5 * res[:, 3].max()]
    sf = np.median(good[:, :3], 0)
    full = (sf * rb + np.array([za0, 0, 0])) * 1.0
    print(f"shift per block spread (x{rb} voxels): {np.round(good[:, :3].max(0) - good[:, :3].min(0), 2)}")
    print(f"full2 relative to full, in voxels of these volumes: dz {full[0]:.1f} dy {full[1]:.1f} dx {full[2]:.1f}")
    print(f"(unbinned: {np.round(full * b, 1)}; params.JOIN_SHIFT = {params.JOIN_SHIFT})")


def profile(d, step):
    """smoothed per-slice mean/std inside the central part of the cylinder"""
    nz, ny, nx = d.shape
    y0, y1 = ny // 2 - ny // 10, ny // 2 + ny // 10
    yy, xx = np.mgrid[y0:y1, :nx]
    core = np.hypot(yy - ny / 2, xx - nx / 2) < 0.4 * nx
    zs = np.arange(0, nz, step)
    m, s = np.empty(len(zs)), np.empty(len(zs))
    for i, z in enumerate(zs):
        v = d[z, y0:y1, :][core]
        m[i], s[i] = v.mean(), v.std()
    k = np.ones(5) / 5
    ms, ss = (np.convolve(np.pad(x, 2, mode="edge"), k, "valid") for x in (m, s))
    ok = (m > 0.9 * np.median(m)) & (s > 0.9 * np.median(s)) & (s < 1.1 * np.median(s))
    z = np.arange(nz)
    return np.interp(z, zs[ok], ms[ok]), np.interp(z, zs[ok], ss[ok]), np.median(m[ok]), np.median(s[ok])


def build(a):
    A = h5py.File(a.full, "r")["exchange/data"]
    B = h5py.File(a.full2, "r")["exchange/data"]
    b = int(A.attrs.get("binning", 1))
    dz, dy, dx = (int(round(v)) for v in (a.shift or np.array(params.JOIN_SHIFT) / b))
    off_a = (0, max(0, -dy), max(0, -dx))
    off_b = (dz, max(0, dy), max(0, dx))
    bl0, bl1 = (dz + v // b for v in params.JOIN_BLEND)
    NZ = max(A.shape[0] + off_a[0], B.shape[0] + off_b[0])
    NY = max(A.shape[1] + off_a[1], B.shape[1] + off_b[1])
    NX = max(A.shape[2] + off_a[2], B.shape[2] + off_b[2])
    step = max(1, 32 // b)
    print(f"profiles (every {step} slices)...", flush=True)
    mA, sA, m0a, s0a = profile(A, step)
    mB, sB, m0b, s0b = profile(B, step)
    m0, s0 = 0.5 * (m0a + m0b), 0.5 * (s0a + s0b)
    print(f"rec12 ({NZ}, {NY}, {NX}); full at {off_a}, full2 at {off_b}; blend [{bl0},{bl1})", flush=True)

    def circle(n, margin=8 // b + 2):
        y, x = np.ogrid[:n, :n]
        c = (n - 1) / 2
        return (y - c) ** 2 + (x - c) ** 2 < (n / 2 - margin) ** 2

    cA, cB = circle(A.shape[1]), circle(B.shape[1])
    t0 = time.time()
    with h5py.File(a.out, "w") as f:
        d = f.create_dataset("exchange/data", (NZ, NY, NX), "f4", chunks=(1, NY, NX))
        d.attrs.update(full_offset_zyx=off_a, full2_offset_zyx=off_b, blend=(bl0, bl1), binning=b,
                       norm_target=(m0, s0), axes="z:y:x", description="rec12: full + full2 joined")
        out, wsum = np.zeros((NY, NX), np.float32), np.zeros((NY, NX), np.float32)
        for z in range(NZ):
            out[:] = 0; wsum[:] = 0
            za, zb = z - off_a[0], z - off_b[0]
            useA, useB = 0 <= za < A.shape[0] and z < bl1, 0 <= zb < B.shape[0] and z >= bl0
            w = (z - bl0) / (bl1 - bl0) if useA and useB else None
            for use, src, c, off, mz, sz, wt in (
                    (useA, A, cA, off_a, mA, sA, 1 - w if w is not None else 1),
                    (useB, B, cB, off_b, mB, sB, w if w is not None else 1)):
                if not use or wt <= 0:
                    continue
                k = za if src is A else zb
                v = (src[k] - mz[k]) * (s0 / sz[k]) + m0
                n = src.shape[1]
                out[off[1]:off[1] + n, off[2]:off[2] + n] += np.where(c, v * wt, 0)
                wsum[off[1]:off[1] + n, off[2]:off[2] + n] += c * wt
            np.divide(out, wsum, out=out, where=wsum > 0)
            out[wsum == 0] = 0
            d[z] = out
            if z % 500 == 0:
                print(f"  slice {z}/{NZ}  {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"done -> {a.out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("register", "build"))
    p.add_argument("--full", required=True)
    p.add_argument("--full2", required=True)
    p.add_argument("--out", default="rec12.h5")
    p.add_argument("--shift", type=float, nargs=3, default=None,
                   help="dz dy dx of full2 in voxels of these volumes (default params.JOIN_SHIFT / binning)")
    a = p.parse_args()
    register(a) if a.cmd == "register" else build(a)
