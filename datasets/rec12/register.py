#!/usr/bin/env python
"""3D shift between the bottom of rec A (full) and the top of rec B (full2).

A = bin-B array of A's slices [za0, ...), B = bin-B array of B's slices [zb0, ...)
(rec12/bin_range.py).  Finds s = (dz, dy, dx) in binned pixels with
    B[z, y, x] ~ A[z + dz, y + dy, x + dx]
1) coarse: phase correlation of whole volumes at 2x the binning (extra 2x2x2 mean)
2) fine: phase correlation of sub-blocks around the coarse shift at the given
   binning, with sub-pixel peak fit; the spread over blocks shows tilt
3) check: normalised cross-correlation of the overlap at the found shift
Prints shifts in binned px and in full-resolution px (x bin), and writes a
figure of the overlap (A, shifted B, difference).
  python register.py A.npy B.npy --bin 8 --za0 20736 --zb0 0 --fig out.png"""
import argparse

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def norm(v):
    v = v - v.mean()
    return v / (v.std() + 1e-12)


def window(shape):
    w = np.ones(shape, np.float32)
    for ax, n in enumerate(shape):
        h = np.hanning(n).astype(np.float32)
        w *= h.reshape([-1 if i == ax else 1 for i in range(len(shape))])
    return w


def phase_corr(a, b):
    """shift s with b(x) ~ a(x + s) (integer, wrapped to +-n/2) and peak height"""
    fa, fb = np.fft.rfftn(a), np.fft.rfftn(b)
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-12
    c = np.fft.irfftn(r, s=a.shape)
    i = np.unravel_index(np.argmax(c), c.shape)
    s = [(-(ii if ii <= n // 2 else ii - n)) for ii, n in zip(i, c.shape)]
    return np.array(s, float), float(c[i]), c, i


def subpixel(c, i):
    out = []
    for ax in range(c.ndim):
        n = c.shape[ax]
        idx = list(i)
        idx[ax] = (i[ax] - 1) % n; ym = c[tuple(idx)]
        idx[ax] = (i[ax] + 1) % n; yp = c[tuple(idx)]
        y0 = c[i]
        den = ym - 2 * y0 + yp
        out.append(0.5 * (ym - yp) / den if den != 0 else 0.0)
    return -np.array(out)                       # same sign convention as phase_corr


def bin2(v):
    z, y, x = (s // 2 * 2 for s in v.shape)
    return v[:z, :y, :x].reshape(z // 2, 2, y // 2, 2, x // 2, 2).mean((1, 3, 5))


def overlap(A, B, s):
    """overlapping parts of A and B for B[z,y,x] ~ A[z+dz, y+dy, x+dx] (integer s)"""
    sl_a, sl_b = [], []
    for d, na, nb in zip(np.round(s).astype(int), A.shape, B.shape):
        lo = max(0, -d); hi = min(nb, na - d)
        sl_b.append(slice(lo, hi)); sl_a.append(slice(lo + d, hi + d))
    return A[tuple(sl_a)], B[tuple(sl_b)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("A"); p.add_argument("B")
    p.add_argument("--bin", type=int, default=8)
    p.add_argument("--za0", type=int, default=0); p.add_argument("--zb0", type=int, default=0)
    p.add_argument("--fig", default=None)
    a = p.parse_args()
    A, B = np.load(a.A), np.load(a.B)
    print(f"A {A.shape}  B {B.shape}  (bin {a.bin})", flush=True)

    # 1) coarse, whole volumes, padded to a common shape
    A2, B2 = bin2(A), bin2(B)
    sh = tuple(max(x, y) for x, y in zip(A2.shape, B2.shape))
    pa = np.zeros(sh, np.float32); pb = np.zeros(sh, np.float32)
    pa[:A2.shape[0], :A2.shape[1], :A2.shape[2]] = norm(A2) * window(A2.shape)
    pb[:B2.shape[0], :B2.shape[1], :B2.shape[2]] = norm(B2) * window(B2.shape)
    s2, h2, _, _ = phase_corr(pa, pb)
    s = 2 * s2
    print(f"coarse shift (bin {2 * a.bin}): {s2}  peak {h2:.3f}  -> bin {a.bin}: {s}", flush=True)

    # 2) fine: blocks of B, matched against A around the coarse shift
    Ao, Bo = overlap(A, B, s)
    nz, ny, nx = Bo.shape
    bz, by, bx = max(16, nz // 2), ny // 3, nx // 3
    res = []
    for z0 in (0, max(0, nz - bz)):
        for y0 in (0, ny // 2 - by // 2, ny - by):
            for x0 in (0, nx // 2 - bx // 2, nx - bx):
                a_ = norm(Ao[z0:z0 + bz, y0:y0 + by, x0:x0 + bx])
                b_ = norm(Bo[z0:z0 + bz, y0:y0 + by, x0:x0 + bx])
                if a_.std() == 0 or b_.std() == 0:
                    continue
                w = window(a_.shape)
                ds, h, c, i = phase_corr(a_ * w, b_ * w)
                ds = ds + subpixel(c, i)
                res.append((z0, y0, x0, *(s + ds), h))
    res = np.array(res)
    print("fine shifts per block (z0, y0, x0 | dz, dy, dx | peak), bin", a.bin)
    for r in res:
        print(f"  {r[0]:5.0f} {r[1]:5.0f} {r[2]:5.0f} | {r[3]:8.2f} {r[4]:8.2f} {r[5]:8.2f} | {r[6]:.3f}")
    good = res[res[:, 6] > 0.5 * res[:, 6].max()]
    sf = np.median(good[:, 3:6], 0)
    spread = good[:, 3:6].max(0) - good[:, 3:6].min(0)
    print(f"shift (median of {len(good)} blocks), bin {a.bin}: {np.round(sf, 2)}  spread {np.round(spread, 2)}")
    full = sf * a.bin
    print(f"full-resolution shift: dz {full[0]:.1f} dy {full[1]:.1f} dx {full[2]:.1f} px; "
          f"B slice 0 = A slice {a.za0 + full[0] - a.zb0:.1f}", flush=True)

    # 3) check
    Ao, Bo = overlap(A, B, sf)
    ncc = float((norm(Ao) * norm(Bo)).mean())
    print(f"overlap {Ao.shape}, normalised cross-correlation {ncc:.3f}", flush=True)
    if a.fig:
        k = Ao.shape[0] // 2
        fig, ax = plt.subplots(2, 3, figsize=(30, 20))
        lo, hi = np.percentile(Ao[k], [1, 99.5])
        for j, (img, t) in enumerate([(Ao[k], "A (full)"), (Bo[k], "B (full2) shifted"),
                                      (norm(Ao[k]) - norm(Bo[k]), "difference")]):
            ax[0, j].imshow(img, cmap="gray", vmin=None if j == 2 else lo, vmax=None if j == 2 else hi)
            ax[0, j].set_title(f"{t}, overlap slice {k}")
        yc = Ao.shape[1] // 2
        for j, (img, t) in enumerate([(Ao[:, yc], "A XZ"), (Bo[:, yc], "B XZ"),
                                      (norm(Ao[:, yc]) - norm(Bo[:, yc]), "diff XZ")]):
            ax[1, j].imshow(img, cmap="gray", aspect="auto")
            ax[1, j].set_title(t)
        plt.tight_layout()
        plt.savefig(a.fig, dpi=40)


if __name__ == "__main__":
    main()
