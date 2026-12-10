"""Geometry check on finished tiles: measures ring overlap, level overlap and rotation axis from a few frames and compares them
with the values in settings.sh.  Writes figure + json, prints WARN lines (never stops the run unless --strict).

    python check_geometry.py --tiles DIR --levels 16 15 ... 1 --rings 1 2 3 --overlap 636 --voverlap 342 --axis 612 \
        --out-png geometry_check.png --out-json geometry_check.json [--tol 3] [--strict]

Tiles: DIR/L<level>_r<ring>.h5, exchange/data (NT, H, W), uniform angle grid over 360 deg.  Uses a few angles of three levels
(lowest, middle, highest of those given).  Pieces:
  ring shift   frame of ring r vs ring r+1 (same angle, same level): ring r+1 sits `shift = W - overlap` columns to the right
  level shift  ring 1 of level L vs L+1 (both row directions tried, the better one is kept): shift = H - voverlap rows
  axis         frame at theta vs theta+180 of ring 1:  p(x, theta+180) = p(2c - x, theta)
All by normalised cross-correlation of high-passed images (so it works on any contrast)."""
import argparse
import json

import h5py
import numpy as np
from scipy.ndimage import uniform_filter, uniform_filter1d

ap = argparse.ArgumentParser()
ap.add_argument("--tiles", required=True)
ap.add_argument("--levels", type=int, nargs="+", required=True)
ap.add_argument("--rings", type=int, nargs="+", default=[1, 2, 3])
ap.add_argument("--overlap", type=float, required=True)
ap.add_argument("--voverlap", type=float, required=True)
ap.add_argument("--axis", type=float, required=True)
ap.add_argument("--tol", type=float, default=3.0, help="px; WARN if a measured value differs from the setting by more")
ap.add_argument("--search", type=int, default=25, help="+- px around the setting")
ap.add_argument("--out-png", default=None)
ap.add_argument("--out-json", default=None)
ap.add_argument("--strict", action="store_true", help="exit 1 on a warning")
a = ap.parse_args()


def tile(L, r):
    return f"{a.tiles}/L{L}_r{r}.h5"


def hp(x, n=41):
    return x - uniform_filter1d(x, n, axis=-1)


def prep(x):
    """blur 4x4 (noise) then high-pass along x: the correlation sees structure, not the slowly varying background"""
    return hp(uniform_filter(x, size=(4, 4)), 61)


def ncc(u, v):
    u = u - u.mean(); v = v - v.mean(); d = np.sqrt((u * u).sum() * (v * v).sum())
    return float((u * v).sum() / d) if d > 0 else 0.0


def frame(L, r, idx, rows=None):
    with h5py.File(tile(L, r), "r") as f:
        d = f["exchange/data"]
        return d[idx, rows[0]:rows[1]].astype(np.float32) if rows else d[idx].astype(np.float32)


with h5py.File(tile(a.levels[0], a.rings[0]), "r") as f:
    NT, H, W = f["exchange/data"].shape
lv = sorted(a.levels); pick = sorted({lv[0], lv[len(lv) // 2], lv[-1]})
ang = [0, NT // 8, NT // 4]                                           # 0, 45, 90 deg
R0, R1 = 300, 2000                                                    # rows without the frame edges
out = dict(NT=NT, H=H, W=W, settings=dict(ring_shift=W - a.overlap, level_shift=H - a.voverlap, axis=a.axis), levels={})
warn = []
curves = {}

for L in pick:
    res = dict(ring={}, level=None, axis=None)
    # --- ring shift r -> r+1
    for r in a.rings[:-1]:
        if not (r + 1 in a.rings): continue
        best = []
        for i in ang[:2]:
            A = prep(frame(L, r, i, (R0, R1))); B = prep(frame(L, r + 1, i, (R0, R1)))
            exp = W - a.overlap; ss = np.arange(int(exp) - a.search, int(exp) + a.search + 1)
            sc = []
            for s in ss:
                n = W - s
                sc.append(ncc(A[:, s:s + n], B[:, :n]) if n > 50 else -1)
            sc = np.array(sc); k = int(np.argmax(sc))
            if 0 < k < len(ss) - 1:                                              # parabolic refinement
                y0, y1, y2 = sc[k - 1], sc[k], sc[k + 1]; k = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2 + 1e-12)
            best.append((float(np.interp(k, np.arange(len(ss)), ss)), float(sc.max()), ss, sc))
        sh = float(np.mean([b[0] for b in best])); q = float(np.mean([b[1] for b in best]))
        res["ring"][r] = dict(shift=sh, overlap=W - sh, ncc=q)
        curves[(L, "ring", r)] = (best[0][2], best[0][3], a.rings and (W - a.overlap), sh)
        if q > 0.15 and abs(sh - (W - a.overlap)) > a.tol:
            warn.append(f"L{L} ring {r}->{r + 1}: shift {sh:.1f} px (overlap {W - sh:.1f}) vs setting {W - a.overlap:.0f} (overlap {a.overlap:.0f}), ncc {q:.2f}")
    # --- level shift L -> L+1 (ring 1)
    nxt = [x for x in sorted(a.levels) if x == L + 1]
    if nxt:
        i = ang[0]; ov = int(a.voverlap); cand = np.arange(ov - a.search, ov + a.search + 1)
        best = None
        for direction in ("next_below", "next_above"):
            A = prep(frame(L, a.rings[0], i)); B = prep(frame(L + 1, a.rings[0], i))
            c0, c1 = W // 2 - 1000, W // 2 + 1000; sc = []
            for o in cand:
                if direction == "next_below": u, v = A[H - o:, c0:c1], B[:o, c0:c1]
                else: u, v = A[:o, c0:c1], B[H - o:, c0:c1]
                sc.append(ncc(u, v))
            sc = np.array(sc); k = int(np.argmax(sc))
            if best is None or sc.max() > best[1].max(): best = (direction, sc, float(cand[k]), k)
        direction, sc, o_best, k = best
        res["level"] = dict(direction=direction, overlap=o_best, shift=H - o_best, ncc=float(sc.max()))
        curves[(L, "level", 1)] = (cand, sc, ov, o_best)
        if sc.max() > 0.15 and abs(o_best - a.voverlap) > a.tol:
            warn.append(f"L{L}->L{L + 1}: overlap {o_best:.0f} rows vs setting {a.voverlap:.0f}, ncc {sc.max():.2f}")
    # --- rotation axis, ring 1
    cs = np.arange(a.axis - 40, a.axis + 40.01, 0.5); sc_all = np.zeros((2, len(cs)))
    for n, i in enumerate(ang[:2]):
        A = hp(frame(L, a.rings[0], i, (R0, R1)).reshape(-1, 20, W).mean(1) if (R1 - R0) % 20 == 0 else frame(L, a.rings[0], i, (R0, R1)))
        B = hp(frame(L, a.rings[0], (i + NT // 2) % NT, (R0, R1)).reshape(-1, 20, W).mean(1) if (R1 - R0) % 20 == 0 else frame(L, a.rings[0], (i + NT // 2) % NT, (R0, R1)))
        x = np.arange(W)
        for k, c in enumerate(cs):
            xm = 2 * c - x; ok = (xm >= 0) & (xm <= W - 1)
            if ok.sum() < 300: sc_all[n, k] = np.nan; continue
            xi = np.clip(np.round(xm[ok]).astype(int), 0, W - 1)
            sc_all[n, k] = ncc(A[:, x[ok]], B[:, xi])
    sc = np.nanmean(sc_all, 0); k = int(np.nanargmax(sc)); c_best = float(cs[k])
    res["axis"] = dict(c=c_best, ncc=float(sc[k]))
    curves[(L, "axis", 1)] = (cs, sc, a.axis, c_best)
    if sc[k] > 0.15 and abs(c_best - a.axis) > a.tol:
        warn.append(f"L{L} axis: {c_best:.1f} px vs setting {a.axis:.1f}, ncc {sc[k]:.2f}")
    out["levels"][L] = res
    print(f"L{L}: " + "  ".join([f"ring{r}->{r + 1} shift {v['shift']:.1f} (ov {v['overlap']:.1f}, ncc {v['ncc']:.2f})" for r, v in res['ring'].items()])
          + (f"  | level ov {res['level']['overlap']:.0f} ({res['level']['direction']}, ncc {res['level']['ncc']:.2f})" if res['level'] else "")
          + f"  | axis {c_best:.1f} (ncc {sc[k]:.2f})", flush=True)

for w in warn: print("WARN", w, flush=True)
out["warnings"] = warn
if not warn: print("geometry OK: measured values agree with the settings within %.1f px" % a.tol)
if a.out_json: json.dump(out, open(a.out_json, "w"), indent=1)
if a.out_png:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    kinds = [("ring", "ring shift (px), setting %.0f" % (W - a.overlap), W - a.overlap), ("level", "level overlap (rows), setting %.0f" % a.voverlap, a.voverlap), ("axis", "rotation axis (px), setting %.1f" % a.axis, a.axis)]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (kind, title, setv) in zip(axs, kinds):
        for (L, kd, r), (xs, sc, _unused, meas) in curves.items():
            if kd != kind: continue
            ax.plot(xs, sc, label=f"L{L}" + (f" r{r}->{r + 1}" if kind == "ring" else ""))
            ax.axvline(meas, ls=":", lw=0.8, color=ax.lines[-1].get_color())
        ax.axvline(setv, color="k", lw=1.5, label="setting"); ax.set_xlim(setv - (a.search if kind != "axis" else 40), setv + (a.search if kind != "axis" else 40)); ax.set_title(title); ax.set_ylabel("NCC"); ax.legend(fontsize=7)
    fig.suptitle("geometry check on tiles (dotted = measured)" + ("   WARNINGS: %d" % len(warn) if warn else "   OK"))
    plt.tight_layout(); plt.savefig(a.out_png, dpi=100)
raise SystemExit(1 if (warn and a.strict) else 0)
