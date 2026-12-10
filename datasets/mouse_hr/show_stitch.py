"""Illustrate the stitching of one projection (angle 0): rings -> 360 deg row -> fold with the 180 deg frame -> levels.
   python show_stitch.py OUTPREFIX [--levels 3 4]  (reads raw tiles; flat/dark corrected; same flip/geometry as settings.sh)"""
import argparse, h5py, numpy as np
D = "/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/mouse_brain_hr_mosaic_L%02d_r%d_s1_001.h5"
ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--levels", type=int, nargs=2, default=(3, 4))
ap.add_argument("--axis", type=float, default=585.0); ap.add_argument("--ov", type=int, default=655); ap.add_argument("--vov", type=int, default=350)
ap.add_argument("--bin", type=int, default=8); ap.add_argument("--theta", type=float, default=0.0); a = ap.parse_args()
H, W = 2368, 4432; SH = W - a.ov; VS = H - a.vov
with h5py.File(D % (1, 3), "r") as f: dk = f["exchange/data_dark"][:].astype(np.float32).mean(0)
def frame(L, r, t):
    with h5py.File(D % (L, r), "r") as f:
        th = f["exchange/theta"][:]; i = int(np.argmin(abs(th - t)))
        fl = np.median(f["exchange/data_white"][:].astype(np.float32), 0)
        p = (f["exchange/data"][i].astype(np.float32) - dk) / np.maximum(fl - dk, 1)
    return p[::-1]                                    # vertical flip only (--no-hflip)
def ringrow(L, t):                                    # 3 rings -> one 360 deg row, linear blend in the overlaps
    Wt = 2 * SH + W; acc = np.zeros((H, Wt), np.float32); wt = np.zeros(Wt, np.float32)
    for r in (1, 2, 3):
        x0 = (r - 1) * SH; w = np.ones(W, np.float32); ramp = np.linspace(0, 1, a.ov, dtype=np.float32)
        if r > 1: w[:a.ov] = ramp
        if r < 3: w[-a.ov:] = ramp[::-1]
        acc[:, x0:x0 + W] += frame(L, r, t) * w; wt[x0:x0 + W] += w
    return acc / wt
def fold(L):
    P0 = ringrow(L, a.theta); P1 = ringrow(L, a.theta + 180); Wt = P0.shape[1]; c = a.axis
    X0 = int(round(2 * c - Wt)); N = Wt - X0                  # direct covers [0,Wt), mirror covers [2c-Wt, 2c]
    out = np.zeros((H, N), np.float32); w = np.zeros(N, np.float32)
    out[:, -X0:-X0 + Wt] += P0; w[-X0:-X0 + Wt] += 1
    M = P1[:, ::-1]                                           # M(x) = P1(2c-x), x from 2c-Wt+... ; index shift
    s = int(round(2 * c)) - (Wt - 1)                          # x of M[0]
    ov0 = max(0, 0 - s)                                       # blend: weight of mirror falls to 0 at x=2c.. use linear in [0,2c]
    wm = np.ones(Wt, np.float32); xs = s + np.arange(Wt)
    ramp = np.clip((2 * c - xs) / (2 * c), 0, 1); wm = np.minimum(1, ramp * 1.0 + (xs < 0))
    wd = np.ones(N, np.float32); xd = X0 + np.arange(N); wd = np.clip(xd / (2 * c), 0, 1) * (xd < 2 * c) + (xd >= 2 * c)
    A = np.zeros((H, N), np.float32); B = np.zeros((H, N), np.float32)
    A[:, -X0:-X0 + Wt] = P0; B[:, s - X0:s - X0 + Wt] = M
    cd = (xd >= 0) & (xd < Wt); cm = (xd >= s) & (xd < s + Wt)
    wd = np.where(cd & cm, np.clip(xd / (2 * c), 0, 1), cd.astype(np.float32)); wm = np.where(cd & cm, 1 - wd, cm.astype(np.float32))
    return (A * wd + B * wm) / np.maximum(wd + wm, 1e-6), X0
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
b = a.bin; vm = (0.3, 1.2)
def binned(im): h, w = im.shape[0] // b * b, im.shape[1] // b * b; return im[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))
lo, hi = a.levels
rows = {L: ringrow(L, a.theta) for L in (lo, hi)}
fig, ax = plt.subplots(3, 1, figsize=(16, 14))
# (1) 360 deg rows of the two levels stacked: hi on top (after the vertical flip)
Wt = rows[lo].shape[1]; st = np.zeros((H + VS, Wt), np.float32); ws = np.zeros((H + VS, 1), np.float32)
ramp = np.linspace(0, 1, a.vov, dtype=np.float32)[:, None]
wl = np.ones((H, 1), np.float32); wl[:a.vov] = ramp[::-1]       # lower level: top rows fade (overlap with upper level)
wh = np.ones((H, 1), np.float32); wh[-a.vov:] = ramp            # upper level: bottom rows fade ... (placed at rows 0..H)
st[:H] += rows[hi] * wh; ws[:H] += wh; st[VS:] += rows[lo] * wl; ws[VS:] += wl
ax[0].imshow(binned(st / ws), cmap="gray", vmin=vm[0], vmax=vm[1], aspect="equal"); ax[0].set_title("360 deg rows: rings 1-3 stitched (overlap %d px), levels L%d (top) and L%d (bottom, overlap %d px), theta=%g" % (a.ov, hi, lo, a.vov, a.theta))
# (2) fold of one level
F, X0 = fold(hi)
ax[1].imshow(binned(F), cmap="gray", vmin=vm[0], vmax=vm[1]); ax[1].set_title("L%d folded: theta=%g direct + theta=%g mirrored about the axis (col %.1f)" % (hi, a.theta, a.theta + 180, a.axis))
Fl, _ = fold(lo); N = F.shape[1]; S = np.zeros((H + VS, N), np.float32); W2 = np.zeros((H + VS, 1), np.float32)
S[:H] += F * wh; W2[:H] += wh; S[VS:] += Fl * wl; W2[VS:] += wl
ax[2].imshow(binned(S / W2), cmap="gray", vmin=vm[0], vmax=vm[1]); ax[2].set_title("final stitched projection (180 deg) of levels L%d + L%d" % (lo, hi))
for x in ax: x.axis("off")
plt.tight_layout(); plt.savefig(a.out + ".png", dpi=90)
