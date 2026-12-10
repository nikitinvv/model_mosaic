"""Bin-16 slices through the middle of each level of a reconstruction -> SLICES.npz (input of sparse_angles.py).
   python make_slices.py REC.h5 OUT.npz --levels 1 16 --step 2017 --height 2368 [--bin 16]
REC.h5: exchange/data (z, y, x), level L (1..N) centred at z = (N - L) * STEP + HEIGHT/2  (highest level on top: descending stack).
For a LOW-RES reconstruction use that reconstruction's own STEP/HEIGHT (rows per level step / frame) and --bin 1,
then adapt the strip geometry in sparse_angles.py (pixel size) - see README."""
import argparse, h5py, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("rec"); ap.add_argument("out")
ap.add_argument("--levels", type=int, nargs=2, default=(1, 16)); ap.add_argument("--step", type=int, default=2017)
ap.add_argument("--height", type=int, default=2368); ap.add_argument("--bin", type=int, default=16); a = ap.parse_args()
d = h5py.File(a.rec, "r")["exchange/data"]; n, N, _ = d.shape; B = a.bin; top = a.levels[1]; out = {}
for L in range(a.levels[0], a.levels[1] + 1):
    z = (top - L) * a.step + a.height // 2; s = d[z]
    out[str(L)] = s[:N // B * B, :N // B * B].reshape(N // B, B, N // B, B).mean((1, 3)).astype(np.float32); print("level", L, "z", z, flush=True)
np.savez(a.out, **out); print("saved", a.out)
