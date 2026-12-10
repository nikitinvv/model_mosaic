"""Stitched low-res overview (angle 0 and 90 deg) with tissue contours at two thresholds; x from the rotation axis."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/data2")
from hr_plan import load_level, LOW, multi_otsu3
b, px = 4, 1.8797e-3
ims = []
for fn, y in LOW:
    im, (H, W) = load_level(fn, 4, b)          # angles 0, 60, 120, 180 -> use idx 0 and 2 (~90 deg at 3 of 4? use 0 and 60)
    ims.append(im)
Hb, Wb = ims[0].shape[1:]
shift = int(round(4.0 / (px * b)))             # binned rows per 4 mm
ncol = 3
fig, axs = plt.subplots(1, 2, figsize=(14, 12))
allA = np.concatenate([i[:, ::4].ravel() for i in ims]); t1, t2 = multi_otsu3(allA); print("thresholds", t1, t2)
for ax, k in zip(axs, (0, 1)):
    canvas = np.full((Hb + 3 * shift, Wb), np.nan, np.float32)
    for j, im in enumerate(ims):
        canvas[j * shift:j * shift + Hb] = im[k]
    # w of canvas row i: (i + 0.5)*b*px - (H-1)/2*px + (-8.5) (level 1)
    w0 = (0.5 * b - (H - 1) / 2) * px - 8.5; w1 = w0 + canvas.shape[0] * b * px
    x0 = (0 - 3024.1) * px; x1 = (W - 3024.1) * px
    ax.imshow(canvas, cmap="gray", vmin=0, vmax=1.2, extent=[x0, x1, w1, w0], aspect="equal")
    X = np.linspace(x0, x1, Wb); Y = np.linspace(w0, w1, canvas.shape[0])
    c = np.nan_to_num(canvas)
    ax.contour(X, Y, c, [t1], colors="c", linewidths=0.5); ax.contour(X, Y, c, [t2], colors="r", linewidths=0.5)
    ax.set_title("angle %d: cyan t=%.2f, red t=%.2f; y axis = w (mm); x = from rotation axis" % (k * 60, t1, t2))
plt.tight_layout(); plt.savefig("/data2/overview.png", dpi=70)
