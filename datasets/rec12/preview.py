#!/usr/bin/env python
"""Bin-8 preview of rec12: intensity match of full2 to full in the overlap,
then the stitched volume around the join with a linear blend, shown as
vertical slices (XZ, YZ).  Also prints the full-resolution geometry of rec12.
  python preview.py A.npy B.npy DZ DY DX  (shift in bin-8 px, from register.py)"""
import sys

import matplotlib
import numpy as np
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = "/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12"
A, B = np.load(sys.argv[1]), np.load(sys.argv[2])
dz, dy, dx = (float(v) for v in sys.argv[3:6])
BIN, ZA0 = 8, 20736
NZ_A, NZ_B, N_A, N_B = 23936, 19686, 20850, 20852     # full-resolution sizes

# B shifted into A's frame (sub-pixel): Bs[z, y, x] = B[z - dz, y - dy, x - dx]
Bs = ndi.shift(B, (dz, dy, dx), order=1, mode="constant", cval=np.nan)
inside = lambda v: np.isfinite(v) & (np.abs(v) > 0)
nz = int(np.floor(dz))
ov = slice(int(np.ceil(dz)) + 2, A.shape[0])                 # overlap slices in A's array
yy, xx = np.mgrid[:A.shape[1], :A.shape[2]]
r = np.hypot(yy - A.shape[1] / 2, xx - A.shape[2] / 2)
core = r < 0.45 * A.shape[1]                                 # inside the sample cylinder
a_ = A[ov][:, core]; b_ = Bs[ov][:, core]
ok = np.isfinite(b_)
a_, b_ = a_[ok], b_[ok]
g, o = np.polyfit(b_, a_, 1)
print(f"overlap intensity: full mean {a_.mean():.4e} std {a_.std():.4e}; "
      f"full2 mean {b_.mean():.4e} std {b_.std():.4e}")
print(f"linear match full2 -> full: A ~ {g:.4f} * B + {o:.4e}  "
      f"(corr {np.corrcoef(a_, b_)[0, 1]:.3f})")

# stitched preview around the join: A on top, B below, linear blend in the overlap
z_end = int(np.ceil(dz)) + B.shape[0]
nzs = max(A.shape[0], z_end)
S = np.full((nzs, A.shape[1], A.shape[2]), np.nan, np.float32)
S[:A.shape[0]] = A
Bm = g * Bs + o
z0, z1 = int(np.ceil(dz)) + 2, A.shape[0]                   # overlap in this array
for z in range(z0, nzs):
    b = Bm[z] if z < Bm.shape[0] else None
    if z < Bm.shape[0] and z >= A.shape[0]:
        S[z] = b
    elif z < z1:
        w = (z - z0) / max(1, z1 - z0 - 1)                   # 0: full ... 1: full2
        S[z] = np.where(np.isfinite(b), (1 - w) * A[z] + w * b, A[z])
S = S[:min(nzs, Bm.shape[0])]
lo, hi = np.nanpercentile(A[ov][:, core][::7], [1, 99.5])
fig, ax = plt.subplots(2, 2, figsize=(30, 24))
for j, (sec, t) in enumerate([(S[:, A.shape[1] // 2], "XZ (y = centre)"),
                              (S[:, :, A.shape[2] // 2], "YZ (x = centre)")]):
    ax[0, j].imshow(sec, cmap="gray", vmin=lo, vmax=hi, aspect="auto")
    for zz, c in ((z0, "c"), (z1, "r")):
        ax[0, j].axhline(zz, color=c, lw=0.8)
    ax[0, j].set_title(f"{t}, bin 8; cyan: full2 starts, red: full ends (blend between)")
    zc = (z0 + z1) // 2
    ax[1, j].imshow(sec[max(0, z0 - 60):z1 + 60, 600:1400], cmap="gray", vmin=lo, vmax=hi,
                    aspect="auto", extent=[600, 1400, z1 + 60, max(0, z0 - 60)])
    ax[1, j].set_title(f"{t} zoom on the join")
plt.tight_layout()
plt.savefig(f"{W}/preview_join_bin8.png", dpi=35)

# full-resolution geometry of rec12 (A's frame; B shifted by DZ, DY, DX * BIN)
DZ, DY, DX = ZA0 + dz * BIN, dy * BIN, dx * BIN
x0 = min(0, DX); x1 = max(N_A, N_B + DX)
y0 = min(0, DY); y1 = max(N_A, N_B + DY)
z1f = max(NZ_A, DZ + NZ_B)
shape = (int(np.ceil(z1f)), int(np.ceil(y1 - y0)), int(np.ceil(x1 - x0)))
print(f"full-res shift of full2 in full's frame: dz {DZ:.1f} dy {DY:.1f} dx {DX:.1f} px")
print(f"rec12 shape {shape} (z, y, x) = {np.prod(shape, dtype=np.float64) * 4 / 1e12:.1f} TB "
      f"nominal float32; full at offset (0, {-y0:.0f}, {-x0:.0f}), "
      f"full2 at ({DZ:.1f}, {DY - y0:.1f}, {DX - x0:.1f}); overlap {NZ_A - DZ:.0f} slices")
