"""Scan plan over the stitched low-res projections at 0 and 90 deg.  python plan_overlay.py plan.json out.png"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0, "/data2")
from hr_plan import load_level, LOW
b, pxl, pxh = 4, 1.8797e-3, 0.456e-3
P = json.load(open(sys.argv[1])); a_lo = P["axis_lo_px"]; tiles = P["tiles"]
A0 = 1812 + 0.2 / pxh; Wh, Hh = 4432, 2368
ims = [load_level(fn, 3, b)[0] for fn, y in LOW]          # angles 0, ~90, ~180
Hb, Wb = ims[0].shape[1:]; H, W = 2748, 5632
shift = int(round(4.0 / (pxl * b)))
fig, axs = plt.subplots(1, 2, figsize=(16, 13))
for ax, k, name in zip(axs, (0, 1), ("0 deg", "90 deg")):
    cv = np.full((Hb + 3 * shift, Wb), np.nan, np.float32)
    for j, im in enumerate(ims): cv[j * shift:j * shift + Hb] = im[k]
    w0 = (0.5 * b - (H - 1) / 2) * pxl - 8.5; w1 = w0 + cv.shape[0] * b * pxl
    x0 = (0 - a_lo) * pxl; x1 = (W - a_lo) * pxl
    ax.imshow(cv, cmap="gray", vmin=0, vmax=1.2, extent=[x0, x1, w1, w0])
    cm = plt.get_cmap("tab10")
    for t in tiles:
        a = A0 - t["SampleInX"] / pxh                    # raw axis column of this tile
        xl, xr = (0 - a) * pxh, (Wh - 1 - a) * pxh        # frame edges relative to the axis (mm)
        yc = t["SampleInY"]
        sparse = t.get("angles", 99999) < max(q.get("angles", 0) for q in tiles)      # grid fillers: 10x fewer angles
        ax.add_patch(Rectangle((xl, yc - Hh * pxh / 2), xr - xl, Hh * pxh, fill=sparse, fc="r" if sparse else "none",
                               alpha=0.35 if sparse else 1, hatch="///" if sparse else None, ec="r" if sparse else cm(t["ring"] - 1), lw=1.4 if sparse else 0.9))
        ax.text((max(xl, -9) + xr) / 2 if t["ring"] == 1 else (xl + xr) / 2, yc, str(t["order"]), color=cm(t["ring"] - 1),
                ha="center", va="center", fontsize=7)
    ax.axvline(0, color="y", lw=0.6, ls=":")
    ax.set_xlim(-6, 11.5); ax.set_ylim(6, -11.5); ax.set_title("angle %s; rings: r1 blue, r2 orange, r3 green; red hatched = sparse angles (10x fewer); numbers = scan order" % name, fontsize=8)
    ax.set_xlabel("distance from rotation axis (mm), right of axis = radii covered"); ax.set_ylabel("sample Y (mm)")
plt.tight_layout(); plt.savefig(sys.argv[2], dpi=65)
