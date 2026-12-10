"""Per level and ring: rotation angles at which the ring's detector strip sees brain (levels 1-9 from the reconstruction).
   python sparse_angles.py SLICES.npz OUT.png [--thr 3e-5]"""
import argparse, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
ap = argparse.ArgumentParser(); ap.add_argument("npz"); ap.add_argument("out"); ap.add_argument("--thr", type=float, default=3e-5)
ap.add_argument("--margin", type=float, default=150, help="px of margin around the strip")
ap.add_argument("--min-gap", type=float, default=10, help="sparse spans shorter than this (deg) are recorded dense: the two dense windows around merge")
ap.add_argument("--min-dense", type=float, default=10, help="dense spans shorter than this (deg) are skipped (left sparse): the two sparse spans around merge")
a = ap.parse_args()


def runs(v):
    """circular runs of equal value in a boolean array: list of (value, start, length)"""
    n = len(v)
    if v.all() or not v.any(): return [(bool(v[0]), 0, n)]
    s0 = int(np.flatnonzero(v != np.roll(v, 1))[0]); w = np.roll(v, -s0); out = []; i = 0
    while i < n:
        j = i
        while j < n and w[j] == w[i]: j += 1
        out.append((bool(w[i]), (s0 + i) % n, j - i)); i = j
    return out


def tidy(see, step_deg):
    """merge short sparse gaps into the dense windows first, then drop dense windows that are still short"""
    see = see.copy(); n = len(see)
    for val, mn in ((False, a.min_gap), (True, a.min_dense)):
        for v, st, ln in runs(see):
            if v == val and ln * step_deg < mn and len(runs(see)) > 1:
                see[(st + np.arange(ln)) % n] = not val
    return see
B, W, AX, S = 16, 4432, 586, 3776; DENSE, SPARSE = 20480, 2048
z = np.load(a.npz); LV = sorted(int(k) for k in z.files); th = np.deg2rad(np.arange(0, 360, 0.25)); res = {}
fig, axs = plt.subplots(4, 4, figsize=(18, 16))
for L in LV:
    s = z[str(L)]; n = s.shape[0]; c = (n - 1) / 2
    m = ndi.binary_opening(s > a.thr, iterations=3); lab, k = ndi.label(m)
    if k:                                                                              # keep all pieces of tissue (not only the biggest), drop specks
        area = ndi.sum(m, lab, range(1, k + 1)); m = np.isin(lab, 1 + np.flatnonzero(area >= 2000))
    ys, xs = np.nonzero(m); X = (xs - c) * B; Y = (ys - c) * B
    row = []
    for r in (1, 2, 3):
        lo = -AX + (r - 1) * S - a.margin; hi = -AX + (r - 1) * S + W + a.margin
        see = np.array([((X * np.cos(t) + Y * np.sin(t) >= lo) & (X * np.cos(t) + Y * np.sin(t) <= hi)).any() for t in th])
        row.append(tidy(see, 0.25))
    res[L] = row
    ax = axs.flat[LV.index(L)]; ax.imshow(s, cmap="gray", vmin=-3e-5, vmax=6e-5); ax.contour(m, [0.5], colors="r", linewidths=0.8)
    ax.set_title("L%d  brain %.1f x %.1f mm" % (L, np.ptp(xs) * B * 0.461e-3, np.ptp(ys) * B * 0.461e-3), fontsize=9); ax.axis("off")
plt.tight_layout(); plt.savefig(a.out.replace(".png", "_masks.png"), dpi=60)
print("level ring  dense%   angles(dense/sparse)  intervals   saved vs 20480")
tot = 0; totfull = 0
for L in LV:
    for r in (1, 2, 3):
        see = res[L][r - 1]; f = see.mean(); N = int(round(f * DENSE + (1 - f) * SPARSE)); iv = int((np.diff(see.astype(int)) == 1).sum() + (see[0] and not see[-1]))
        tot += N; totfull += DENSE
        print("%3d %3d  %6.1f   %6d              %3d       %5.1f%%" % (L, r, 100 * f, N, iv, 100 * (1 - N / DENSE)))
print("levels %d-%d total angles %d vs %d (-%.1f%%)" % (LV[0], LV[-1], tot, totfull, 100 * (1 - tot / totfull)))
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
for r in (1, 2, 3):
    img = np.array([res[L][r - 1] for L in LV]); ax[r - 1].imshow(img, aspect="auto", cmap="Greens", extent=[0, 360, LV[-1] + 0.5, LV[0] - 0.5])
    ax[r - 1].set_title("ring %d: dark = brain in view (dense)" % r); ax[r - 1].set_xlabel("rotation angle, deg"); ax[r - 1].set_xticks(range(0, 361, 90))
ax[0].set_ylabel("level"); plt.tight_layout(); plt.savefig(a.out, dpi=80)

# ---- coverage strips: one row per tile, dense (brain in view) green, sparse grey; list of dense angle windows
deg = np.rad2deg(th); fig, ax = plt.subplots(figsize=(15, 17)); yt = []; yl = []; y = 0
print("\ndense angle windows (deg, reconstruction angle):")
for L in LV:
    for r in (1, 2, 3):
        see = res[L][r - 1]
        ax.broken_barh([(0, 360)], (y - 0.4, 0.8), color="0.85")
        idx = np.flatnonzero(np.diff(np.r_[0, see.astype(int), 0]))
        wins = [(deg[i], (deg[j - 1] if j - 1 < len(deg) else 360) + 0.25) for i, j in zip(idx[::2], idx[1::2])]
        ax.broken_barh([(w0, w1 - w0) for w0, w1 in wins], (y - 0.4, 0.8), color=["#4c78a8", "#f58518", "#54a24b"][r - 1])
        print("L%d r%d: %s" % (L, r, ", ".join("%.1f-%.1f" % w for w in wins) if wins else "none (sparse all round)"))
        yt.append(y); yl.append("L%d r%d  %2.0f%%" % (L, r, 100 * see.mean())); y -= 1
    y -= 0.4
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8); ax.set_xlim(0, 360); ax.set_xticks(range(0, 361, 30)); ax.set_xlabel("rotation angle, deg")
ax.set_title("angle coverage per tile: colour = dense (brain in view of the strip), grey = sparse"); plt.tight_layout(); plt.savefig(a.out.replace(".png", "_strips.png"), dpi=80)

# ---- scan time for several dense angle counts (sparse windows = 1 in 10 of the dense angles)
EXPO, OVH, SEG_OVH = 0.05, 42.0, 15.0            # s per frame; s per scan (flats, moves; from the log: 1066 s for 20480 frames); s per extra angle segment (guess)
print("\nscan time, exposure %.2f s, %d s per scan, %d s per extra segment:" % (EXPO, OVH, SEG_OVH))
tiles = [(L, r) for L in LV for r in (1, 2, 3)]
for dense in (20480, 25600, 32000):
    tot = 0; secs = 0
    for L, r in tiles:
        see = res[L][r - 1]; f = see.mean(); nseg = max(1, len(runs(see)) // 2 if 0 < f < 1 else 1)
        Nt = f * dense + (1 - f) * dense / 10; tot += Nt; secs += Nt * EXPO + OVH + (nseg - 1) * SEG_OVH
    print("dense %6d: %9.0f angles, %5.1f h   (all tiles full dense: %5.1f h)" % (dense, tot, secs / 3600, (len(tiles) * (dense * EXPO + OVH)) / 3600))

# ---- dump the dense windows (deg, [start, end) in 0..360, split at 0/360) for the plan generator
import json
dump = {}
for L in LV:
    for r in (1, 2, 3):
        see = res[L][r - 1]; idx = np.flatnonzero(np.diff(np.r_[0, see.astype(int), 0]))
        dump["%d_%d" % (L, r)] = [[float(deg[i]), float(deg[j - 1] + 0.25) if j - 1 < len(deg) else 360.0] for i, j in zip(idx[::2], idx[1::2])]
json.dump(dump, open(a.out.replace(".png", "_windows.json"), "w"), indent=0)
