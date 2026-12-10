"""Rotation axis from the overlap of projection(theta) and the mirrored projection(theta+180),
at full resolution, per scan and height (row band): normalized cross-correlation of the
overlapping columns as a function of the axis (tomocupy convention: p(theta)[x] = p(theta+180)[2c - x]).
Independent of the reconstruction (complements the entropy of try slices)."""
import sys, h5py, numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
D = "/gdata/dm/2BM/2026-10/2026-10-Nikitin-0/data/Shoffstall_OsO4_mosaic/test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_"
s, H = sys.argv[1], 4852
guess = float(sys.argv[2]); BAND = 128
f = h5py.File(f"{D}{s}_fixed.h5", "r"); d = f["exchange/data"]; th = f["exchange/theta"][:]
nproj, _, W = d.shape
angles = np.arange(0, 180, 15)                        # 12 pairs
out = []
for ns in (0.1, 0.5, 0.9):
    r0 = int(ns * (H - 1)) - BAND // 2; rs = slice(r0, r0 + BAND)
    dk = f["exchange/data_dark"][:, rs].astype(np.float32).mean(0)
    fl = f["exchange/data_white"][:20, rs].astype(np.float32).mean(0) - dk
    def L(i):
        p = -np.log(np.clip((d[i, rs].astype(np.float32) - dk) / np.maximum(fl, 1), 1e-3, None))
        return p - gaussian_filter(p, 8)              # high-pass: edges only
    P = []
    for a in angles:
        i = int(np.argmin(np.abs(th - a))); j = int(np.argmin(np.abs(th - (th[i] + 180))))
        P.append((L(i), L(j)))
    cs = np.arange(guess - 8, guess + 8.01, 0.25)
    x = np.arange(W, dtype=np.float64); zz = np.arange(BAND)[:, None]
    sc = []
    for c in cs:
        xs = 2 * c - x; m = (xs >= 0) & (xs <= W - 1) & (x > 8)
        v = []
        for a_, b_ in P:
            bm = map_coordinates(b_, [np.broadcast_to(zz, (BAND, m.sum())), np.broadcast_to(xs[m][None], (BAND, m.sum()))], order=1)
            am = a_[:, m]; v.append(np.corrcoef(am.ravel(), bm.ravel())[0, 1])
        sc.append(np.mean(v))
    sc = np.array(sc); j = int(np.argmax(sc))
    best = cs[j]
    if 0 < j < len(sc) - 1:
        den = sc[j - 1] - 2 * sc[j] + sc[j + 1]
        if den < 0: best = cs[j] + 0.25 * 0.5 * (sc[j - 1] - sc[j + 1]) / den
    row = int(ns * (H - 1))
    print(f"OVERLAP {s} {row} {best:.2f} {sc.max():.3f}", flush=True)
    np.save(f"/home/beams2/VNIKITIN/mosaic_runs/axes_full/overlap_{s}_{ns}.npy", np.stack([cs, sc]))
