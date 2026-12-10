"""Brightness gains from the tiles' process/band_stats (used by stitch_paganin.py).

Per angle and 16-row band, log ratios of band means smoothed over angles:
  rings   right(k) / left(k+1), chained from ring 1
  levels  bottom(upper) / top(lower), averaged over all rings, chained from the top
  fold    mirror / direct half over the axis tile's columns around the axis
"""
import h5py
import numpy as np
from scipy.ndimage import uniform_filter1d


def smooth(x, n, mode):
    return uniform_filter1d(x, n, axis=0, mode=mode) if n and n > 1 else x


def compute(levels, files, center, match_overlap=501, match_level=501, match_fold=0, log=print):
    """levels: tile names per level (top to bottom, rings in column order); files: name -> path.
    Returns scans, gain (ntiles, NT, nb), fold (nlevels, NH, nb) log-ratio, band_rows."""
    st, attrs, theta = {}, None, None
    for lv in levels:
        for s in lv:
            with h5py.File(files[s], "r") as f:
                d = f["process/band_stats"]
                st[s] = d[...].astype(np.float64)              # (nb, 5, NT)
                attrs = dict(d.attrs)
                th = f["exchange/theta"][:].astype(np.float64)
                if theta is None:
                    theta = th
                elif len(th) != len(theta):
                    raise SystemExit(f"scan {s}: {len(th)} angles, others {len(theta)}")
    nb, _, NT = st[levels[0][0]].shape
    H, VOV, m = int(attrs["H"]), int(attrs["voverlap"]), int(attrs["margin"])
    zrows = int(attrs["slab_rows"])
    R0, R1 = (int(x) for x in attrs["rows"])
    eps = 1e-12

    def lg(x):
        return np.log(np.maximum(x, eps))

    gain = {}
    # rings (log gains, per level)
    for i, lv in enumerate(levels):
        acc = np.zeros((NT, nb))
        gain[lv[0]] = acc.copy()
        for k in range(1, len(lv)):
            right, left = st[lv[k - 1]][:, 0, :].T, st[lv[k]][:, 1, :].T     # (NT, nb)
            acc = acc + smooth(lg(right) - lg(left), match_overlap, "wrap")
            gain[lv[k]] = acc.copy()

    # levels: overlap rows of every ring (with its ring gain), averaged over rings
    def rows_in(b, r0, r1):
        z0 = R0 + b * zrows
        return max(0, min(r1, z0 + zrows) - max(r0, z0))
    w_bot = np.array([rows_in(b, H - VOV + m, H - m) for b in range(nb)], float)
    w_top = np.array([rows_in(b, m, VOV - m) for b in range(nb)], float)

    def band_mean(s, kind, w):         # (NT,) log of the row-weighted mean
        v = st[s][:, kind, :].T * np.exp(gain[s])                      # (NT, nb)
        return lg((v * w[None]).sum(1) / w.sum())
    lev = [np.zeros(NT)]
    for i in range(1, len(levels)):
        up, lo = levels[i - 1], levels[i]
        if w_bot.sum() == 0 or w_top.sum() == 0 or len(up) != len(lo):
            log(f"level {i}: no level-overlap rows in these tiles -> level gain 1")
            lev.append(lev[-1].copy())
            continue
        lr = np.stack([band_mean(su, 4, w_bot) - band_mean(sl, 3, w_top) for su, sl in zip(up, lo)])
        g = smooth(lr.mean(0), match_level, "wrap")                  # (NT,)
        lev.append(lev[-1] + g)
        # left over at each ring's vertical seam
        r = smooth(lr.T, match_level, "wrap") - g[:, None]           # (NT, rings)
        log(f"level {i}: gain vs level {i - 1} mean {np.exp(g).mean():.5f} min {np.exp(g).min():.5f} "
              f"max {np.exp(g).max():.5f}")
        log(f"level {i}: vertical seam per ring after gains, log ratio mean (max |.|): " +
              ", ".join(f"r{k + 1} {r[:, k].mean():+.4f} ({np.abs(r[:, k]).max():.4f})"
                        for k in range(r.shape[1])))
    for i, lv in enumerate(levels):
        for s in lv:
            gain[s] = gain[s] + lev[i][:, None]
        log(f"level {i}: tile gains (mean over angles and bands): " + ", ".join(
            f"{s} {np.exp(gain[s]).mean():.5f}" for s in lv))
    # fold: theta / theta+180 over the axis tile's columns around the axis
    i180 = int(np.argmin(np.abs(theta - (theta[0] + 180))))
    NH = min(i180, NT - i180)
    W, OV = int(attrs["W"]), int(attrs["overlap"])
    k_ax = int(round((center - int(attrs["axis"])) / (W - OV)))      # tile holding the axis
    if not (0 <= k_ax < len(levels[0])) or abs(center - k_ax * (W - OV) - int(attrs["axis"])) > 2:
        raise SystemExit(f"--center {center}: no tile has its stats axis {attrs['axis']} there "
                         f"(tile step {W - OV}, {len(levels[0])} tiles)")
    Wv = (len(levels[0]) - 1) * (W - OV) + W                  # stitched width, as stitch_fold
    left = int(center) < Wv // 2                             # axis in the left half
    fold = np.zeros((len(levels), NH, nb), np.float32)
    if match_fold:
        for i, lv in enumerate(levels):
            lfb = lg(st[lv[k_ax]][:, 2, :].T) + gain[lv[k_ax]]   # (NT, nb), with the axis tile's gains
            th_a, th_b = lfb[:NH], lfb[i180:i180 + NH]           # theta, theta+180
            direct, mirror = (th_b, th_a) if left else (th_a, th_b)
            fold[i] = smooth(mirror - direct, match_fold, "nearest")
            log(f"level {i}: fold mirror/direct min {np.exp(fold[i]).min():.4f} "
                  f"max {np.exp(fold[i]).max():.4f}")
    return dict(scans=np.array([s for lv in levels for s in lv]),
                gain=np.stack([np.exp(gain[s]) for lv in levels for s in lv]).astype(np.float32),
                fold=fold, band_rows=zrows)
