"""Rotation axis (raw column) of an off-axis 360 deg tile: p(x, theta+180) = p(2c - x, theta).
Normalised cross-correlation of the high-passed -log images over the overlap region, for several
angle pairs; scans c in half-pixel steps.   python axis_ncc.py FILE [--range 150 1500]"""
import argparse, h5py, numpy as np
from scipy.ndimage import uniform_filter1d
ap = argparse.ArgumentParser(); ap.add_argument("file"); ap.add_argument("--range", type=float, nargs=2, default=(150, 1500))
ap.add_argument("--rows", type=int, nargs=2, default=(300, 2000)); ap.add_argument("--hp", type=int, default=41); a = ap.parse_args()
with h5py.File(a.file, "r") as f:
    d = f["exchange/data"]; N, H, W = d.shape; th = f["exchange/theta"][:]
    r0, r1 = a.rows
    fl = np.median(f["exchange/data_white"][:, r0:r1].astype(np.float32), 0)
    dk = f["exchange/data_dark"][:, r0:r1].astype(np.float32).mean(0) if f["exchange/data_dark"].shape[0] > 1 else 0
    def img(i):
        p = -np.log(np.clip((d[i, r0:r1].astype(np.float32) - dk) / np.maximum(fl - dk, 1), 1e-3, None))
        p = p[:(r1 - r0) // 20 * 20].reshape(-1, 20, W).mean(1)                 # bin rows by 20
        return p - uniform_filter1d(p, a.hp, axis=1)                            # high-pass along x
    pairs = []
    for t in (0, 45, 90, 135):
        i = int(np.argmin(abs(th - t))); j = int(np.argmin(abs(th - (t + 180))))
        pairs.append((img(i), img(j)))
cs = np.arange(a.range[0], a.range[1], 0.5); score = np.zeros((len(pairs), len(cs)))
x = np.arange(W)
for k, c in enumerate(cs):
    xm = 2 * c - x; ok = (xm >= 0) & (xm <= W - 1) & (x >= 0)
    if ok.sum() < 300: score[:, k] = np.nan; continue
    xs = x[ok]; xi = np.round(xm[ok]).astype(int)
    for q, (A, B) in enumerate(pairs):
        u = A[:, xs]; v = B[:, xi]; u = u - u.mean(); v = v - v.mean()
        score[q, k] = (u * v).sum() / np.sqrt((u * u).sum() * (v * v).sum() + 1e-30)
m = np.nanmean(score, 0)
for q in range(len(pairs)):
    print("pair %d deg: best c = %.1f (ncc %.3f)" % ((0, 45, 90, 135)[q], cs[np.nanargmax(score[q])], np.nanmax(score[q])))
o = np.argsort(-np.nan_to_num(m, nan=-9))[:3]
print("mean over pairs: best c = %s   ncc %s" % (", ".join("%.1f" % cs[i] for i in o), ", ".join("%.3f" % m[i] for i in o)))
