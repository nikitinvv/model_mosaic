"""Full-resolution axis search results (try_full.sh): fit the axis tilt, compare with
the earlier binned values, and save the slices at the fitted axis for inspection.

  axis(scan k, row r) = a_k + s (r - mid)          (per-scan axis, shared slope)
  axis(Z) = c0 + s Z,  Z = k * STEP + r            (one straight line through the mosaic)
"""
import glob, os, re, sys, numpy as np, tifffile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt

A = "/home/beams2/VNIKITIN/mosaic_runs/axes_full"
PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "png_axes_full"); os.makedirs(PNG, exist_ok=True)
SCANS = ["056", "057", "058", "059", "060"]; H = 4852; STEP = 4432; mid = (H - 1) / 2
OLD = dict(slope=0.0013, axes=[437.2, 443.0, 448.7, 454.5, 460.3])     # binned (4x4) result


def entropy(im, ref):
    n = im.shape[0]; c = n // 2; a = np.asarray(im[c - n // 8:c + n // 8, c - n // 8:c + n // 8])
    h, _ = np.histogram(a, 256, range=np.percentile(ref[c - n // 8:c + n // 8, c - n // 8:c + n // 8], [0.5, 99.5]))
    p = h[h > 0] / h.sum(); return -np.sum(p * np.log(p))


pts = []                 # (k, row, best, curve centers, curve values, files)
for d in sorted(glob.glob(f"{A}/0??_0.?")):
    s, ns = os.path.basename(d).split("_"); k = SCANS.index(s)
    fs = sorted(glob.glob(f"{d}/try/*.tiff"), key=lambda f: float(re.search(r"center([0-9.]+?)\.tiff", f).group(1)))
    if not fs:
        continue
    cs = np.array([float(re.search(r"center([0-9.]+?)\.tiff", f).group(1)) for f in fs])
    ims = [tifffile.memmap(f, mode="r") for f in fs]; ref = np.asarray(ims[len(ims) // 2])  # crops read lazily
    e = np.array([entropy(im, ref) for im in ims])
    j = int(np.argmin(e)); jj = slice(max(j - 2, 0), min(j + 3, len(e)))      # parabola around the minimum
    if jj.stop - jj.start >= 3:
        p = np.polyfit(cs[jj], e[jj], 2); best = -p[1] / (2 * p[0]) if p[0] > 0 else cs[j]
    else:
        best = cs[j]
    row = int(float(ns) * (H - 1))
    pts.append((k, row, best, cs, e, fs))
    print(f"scan {s} row {row:4d}: best {best:6.2f} (grid min {cs[j]})")

k = np.array([p[0] for p in pts]); r = np.array([p[1] for p in pts]); b = np.array([p[2] for p in pts])
# model 1: per-scan axis + shared slope
G = np.zeros((len(b), len(SCANS) + 1)); G[np.arange(len(b)), k] = 1; G[:, -1] = r - mid
sol = np.linalg.lstsq(G, b, rcond=None)[0]; ax1, s1 = sol[:-1], sol[-1]; res1 = b - G @ sol
# model 2: one straight line through the stacked frame
Z = k * STEP + r
s2, c2 = np.polyfit(Z, b, 1); res2 = b - (s2 * Z + c2)
print(f"\nmodel 1 (per-scan axis, shared slope): slope {s1:.5f} ({np.degrees(np.arctan(s1)):.4f} deg), "
      f"rms residual {res1.std():.2f} px")
print("  axes at mid-height:", np.round(ax1, 1))
print(f"model 2 (one line through the mosaic):  slope {s2:.5f} ({np.degrees(np.arctan(s2)):.4f} deg), "
      f"rms residual {res2.std():.2f} px; axis at mid of each scan:",
      np.round([s2 * (kk * STEP + mid) + c2 for kk in range(len(SCANS))], 1))
print(f"previous (binned): slope {OLD['slope']}, axes {OLD['axes']}")
print("difference new - previous at mid-height:", np.round(ax1 - np.array(OLD["axes"]), 1))

# plot
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
ax[0].plot(Z, b, "ko", label="full-res best")
zz = np.linspace(0, (len(SCANS) - 1) * STEP + H, 200)
ax[0].plot(zz, s2 * zz + c2, "b-", label=f"one line, slope {s2:.5f}")
for kk in range(len(SCANS)):
    rr = np.array([0, H - 1]); ax[0].plot(kk * STEP + rr, ax1[kk] + s1 * (rr - mid), "r-", lw=2)
    ax[0].plot(kk * STEP + rr, OLD["axes"][kk] + OLD["slope"] * (rr - mid), "g--")
ax[0].plot([], [], "r-", label=f"per-scan + shared slope {s1:.5f}"); ax[0].plot([], [], "g--", label="previous (binned)")
ax[0].set_xlabel("stitched row Z"); ax[0].set_ylabel("axis (tomocupy, unbinned px)"); ax[0].legend()
for p in pts:
    ax[1].plot(p[3] - p[2], p[4] - p[4].min(), lw=1)
ax[1].set_xlabel("center - best (px)"); ax[1].set_ylabel("entropy - min"); ax[1].set_title("entropy curves (all positions)")
fig.tight_layout(); fig.savefig(f"{PNG}/axis_fit.png", dpi=70); plt.close(fig)

# slices at the fitted axis (model 1), and a strip -2..+2 px around it
for (kk, row, best, cs, e, fs), res in zip(pts, res1):
    c_fit = ax1[kk] + s1 * (row - mid)
    jf = int(np.argmin(np.abs(cs - c_fit)))
    im = tifffile.imread(fs[jf]); n = im.shape[0]; c = n // 2
    lo, hi = np.percentile(im[c - n // 3:c + n // 3, c - n // 3:c + n // 3], [0.5, 99.5])
    tag = f"{SCANS[kk]}_row{row:04d}_axis{cs[jf]:.1f}"
    plt.imsave(f"{PNG}/{tag}_full.png", np.clip(im[::2, ::2], lo, hi), cmap="gray", vmin=lo, vmax=hi)
    w = 1000
    plt.imsave(f"{PNG}/{tag}_center.png", np.clip(im[c - w:c + w, c - w:c + w], lo, hi), cmap="gray", vmin=lo, vmax=hi)
    js = [j for j in range(jf - 4, jf + 5, 2) if 0 <= j < len(fs)]
    fig, ax = plt.subplots(1, len(js), figsize=(5 * len(js), 5))
    for x, j in zip(np.atleast_1d(ax), js):
        a_ = np.asarray(tifffile.memmap(fs[j], mode="r")[c - 500:c + 500, c - 500:c + 500])
        x.imshow(a_, cmap="gray", vmin=lo, vmax=hi); x.set_title(f"axis {cs[j]:.1f}" + ("  <- fit" if j == jf else "")); x.axis("off")
    fig.suptitle(f"scan {SCANS[kk]} row {row}: center 1000x1000 px, axis -2..+2 px around the fit")
    fig.tight_layout(); fig.savefig(f"{PNG}/{tag}_strip.png", dpi=60); plt.close(fig)
print("PNGs:", PNG)
