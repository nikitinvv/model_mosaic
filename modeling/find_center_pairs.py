#!/usr/bin/env python
"""Rotation axis of a 360 deg off-axis scan from theta / theta+180 pairs.

The frame at theta+180 is the mirror image of the frame at theta about the
axis.  For a few pairs: dark/flat correct, paste the tiles side by side
(--tiles file:column:bright_ratio), -log, mirror the second frame and find
the shift by phase correlation.  Prints the physical axis column and the
value tomocupy --rotation-axis (and stitch_fold.py --center) takes.

    python find_center_pairs.py --theta 0 359.9118 --rows 1000 1400 \\
        --tiles A.h5:0:0.617 B.h5:3176:1
"""
import argparse

import h5py
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--tiles", nargs="+", required=True, help="file:column:bright_ratio")
p.add_argument("--theta", type=float, nargs=2, default=None)
p.add_argument("--rows", type=int, nargs=2, default=(1000, 1400))
p.add_argument("--frames", type=int, nargs="+", default=[0, 2000, 4000, 6000])
p.add_argument("--search", type=float, nargs=2, default=None,
               help="axis range to search (physical columns); default: all")
a = p.parse_args()

tiles = [(f, int(c), float(b)) for f, c, b in (t.split(":") for t in a.tiles)]
r0, r1 = a.rows
with h5py.File(tiles[0][0], "r") as f:
    NT, H, W = f["exchange/data"].shape
    theta = (np.linspace(a.theta[0], a.theta[1], NT) if a.theta
             else f["exchange/theta"][:])
i180 = int(np.argmin(np.abs(theta - theta[0] - 180)))
Wv = max(c for _, c, _ in tiles) + W


def wide(i):
    """dark/flat corrected tiles averaged into one wide frame, -log"""
    acc = np.zeros((r1 - r0, Wv)); cnt = np.zeros(Wv)
    for fn, c, br in tiles:
        with h5py.File(fn, "r") as f:
            dk = f["exchange/data_dark"][:, r0:r1].mean(0)
            fl = f["exchange/data_white"][:, r0:r1].mean(0)
            x = f["exchange/data"][i, r0:r1].astype(np.float64)
        acc[:, c:c + W] += (x - dk) / np.maximum((fl - dk) / br, 1)
        cnt[c:c + W] += 1
    return -np.log(np.clip(acc / cnt, 1e-3, None))


def highpass(x, k=15):
    """subtract a running mean along x and y: keep edges, drop the level"""
    from scipy.ndimage import uniform_filter
    return x - uniform_filter(x, k)


def axis_search(A, P, c0, c1):
    """axis c (step 0.5) maximising the correlation of A[:, x] and
    P[:, 2c - x] over their overlap; P = frame at theta + 180"""
    n = A.shape[1]
    best = []
    for d in range(int(2 * c0), int(2 * c1) + 1):      # d = 2c
        lo, hi = max(0, d - (n - 1)), min(n - 1, d)    # x with 0 <= d-x < n
        if hi - lo < 200:
            best.append(-1); continue
        x = A[:, lo:hi + 1]
        y = P[:, d - hi:d - lo + 1][:, ::-1]           # P[:, d - x]
        x = x - x.mean(); y = y - y.mean()
        best.append(float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum())))
    best = np.array(best)
    k = int(np.argmax(best))
    if 0 < k < len(best) - 1:                          # subpixel
        l, m, r = best[k - 1:k + 2]
        k = k + 0.5 * (l - r) / (l - 2 * m + r)
    return (int(2 * c0) + k) / 2, float(best.max())


print(f"{len(tiles)} tiles, wide frame {Wv}, rows {r0}:{r1}, 180 deg pair "
      f"offset {i180} ({theta[i180] - theta[0]:.4f} deg)")
axes = []
c0, c1 = a.search if a.search else (100, Wv - 100)
for i in a.frames:
    A, P = highpass(wide(i)), highpass(wide(i + i180))
    c, q = axis_search(A, P, c0, c1)
    axes.append(c)
    print(f"  frames {i} / {i + i180}: axis {c:.2f}  (correlation {q:.3f})")
c = float(np.median(axes))
tc = c + 1 if c < Wv / 2 else c       # tomocupy mirrors c-1 to Wv-c
print(f"axis: physical column {c:.2f}  ->  tomocupy --rotation-axis {tc:.1f}")
