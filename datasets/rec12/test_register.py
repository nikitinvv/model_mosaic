import numpy as np, subprocess, sys
R = "/data2/19BM/2026-11-Boyer-1026094_rec/rec12"
A = np.load(f"{R}/full_z20736-23936_bin8.npy")
dz, dy, dx = 55, -17, 213
# B[z,y,x] = A[z+dz, y+dy, x+dx]  over a region inside A, plus noise
z = np.arange(0, 300); y = np.arange(40, 2500); x = np.arange(0, 2300)
B = A[np.ix_(z + dz, y + dy, x + dx)].copy()
B += np.random.default_rng(0).normal(0, B.std() * 0.3, B.shape).astype(np.float32)
np.save("/local/vnikitin_testB.npy", B)
print("true shift for B (with its own origin y0=40):", (dz, dy + 40, dx), flush=True)
