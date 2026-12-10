#!/usr/bin/env python
"""Full-resolution refinement of the full -> full2 shift on a few cubes in the
overlap (phase correlation with sub-pixel peak).  Start values from bin 8:
B[z, y, x] ~ A[z + DZ, y + DY, x + DX].
  python refine_fullres.py A.h5 B.h5 DZ DY DX [CUBE]"""
import sys

import h5py
import numpy as np

sys.path.insert(0, "/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12")
from register import norm, phase_corr, subpixel, window  # noqa: E402

fa, fb = sys.argv[1], sys.argv[2]
DZ, DY, DX = (float(v) for v in sys.argv[3:6])
C = int(sys.argv[6]) if len(sys.argv) > 6 else 256
A = h5py.File(fa, "r")["exchange/data"]
B = h5py.File(fb, "r")["exchange/data"]
iz, iy, ix = int(round(DZ)), int(round(DY)), int(round(DX))
nzA, ny, nx = A.shape
res = []
grid = [(int(fy * ny) - C // 2, int(fx * nx) - C // 2)
        for fy in (0.25, 0.5, 0.75) for fx in (0.25, 0.5, 0.75)]
for zb in (1100,):                                     # full2 slices in the overlap centre
    for yb, xb in grid:
        b = B[zb:zb + C, yb:yb + C, xb:xb + C]
        a = A[zb + iz:zb + iz + C, yb + iy:yb + iy + C, xb + ix:xb + ix + C]
        w = window(a.shape)
        s, h, c, i = phase_corr(norm(a) * w, norm(b) * w)
        s = s + subpixel(c, i)
        tot = np.array([iz, iy, ix]) + s
        res.append((zb, yb, xb, *tot, h))
        print(f"cube B[{zb},{yb},{xb}] +{C}: shift dz {tot[0]:.2f} dy {tot[1]:.2f} dx {tot[2]:.2f}  peak {h:.3f}",
              flush=True)
res = np.array(res)
good = res[res[:, 6] > 0.5 * res[:, 6].max()]
m = np.median(good[:, 3:6], 0)
print(f"full-res shift (median of {len(good)} cubes): dz {m[0]:.2f} dy {m[1]:.2f} dx {m[2]:.2f}; "
      f"spread {np.round(good[:, 3:6].max(0) - good[:, 3:6].min(0), 2)}")

# affine fit in the plane: d = t + M (p - c), p = cube centre (y, x)
P = good[:, 1:3] + C / 2 - np.array([ny / 2, nx / 2])
X = np.c_[np.ones(len(P)), P]
fit_y, *_ = np.linalg.lstsq(X, good[:, 4], rcond=None)
fit_x, *_ = np.linalg.lstsq(X, good[:, 5], rcond=None)
ry = good[:, 4] - X @ fit_y; rx = good[:, 5] - X @ fit_x
print(f"dy = {fit_y[0]:.2f} + {fit_y[1]:.2e}*y + {fit_y[2]:.2e}*x   (rms resid {ry.std():.2f})")
print(f"dx = {fit_x[0]:.2f} + {fit_x[1]:.2e}*y + {fit_x[2]:.2e}*x   (rms resid {rx.std():.2f})")
rot = 0.5 * (fit_y[2] - fit_x[1]); scale = 0.5 * (fit_y[1] + fit_x[2])
print(f"rotation {np.degrees(rot) * 1000:.2f} mdeg; scale {scale:.2e}; "
      f"max effect at the cylinder edge (r=10400): {abs(rot) * 10400:.2f} px rot, {abs(scale) * 10400:.2f} px scale")
