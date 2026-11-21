"""Same slices from two test-slab reconstructions side by side (each own grey scale)."""
import sys, os, h5py, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A, B, la, lb = sys.argv[1:5]
PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "png_cmp_tests"); os.makedirs(PNG, exist_ok=True)
def rec(p): return h5py.File(p, "r")["exchange/data"]
a, b = rec(A), rec(B); nz, n, _ = a.shape; c = n // 2
def show(ims, titles, fn, size):
    fig, ax = plt.subplots(1, 2, figsize=(2 * size, size))
    for x, im, t in zip(ax, ims, titles):
        lo, hi = np.percentile(im, [0.5, 99.5]); x.imshow(im, cmap="gray", vmin=lo, vmax=hi, aspect="auto"); x.set_title(t); x.axis("off")
    fig.tight_layout(); fig.savefig(f"{PNG}/{fn}", dpi=60); plt.close(fig)
for z in (66, 226):
    w = 1200
    show([a[z, c - w:c + w, c - w:c + w], b[z, c - w:c + w, c - w:c + w]], [f"slice {z}  {la}", f"slice {z}  {lb}"], f"slice_{z:03d}_center.png", 10)
    show([a[z, ::4, ::4], b[z, ::4, ::4]], [f"slice {z}  {la}", f"slice {z}  {lb}"], f"slice_{z:03d}_full.png", 10)
for tag, sl in (("XZ", np.s_[:, c, c - 3000:c + 3000]), ("YZ", np.s_[:, c - 3000:c + 3000, c])):
    show([a[sl], b[sl]], [f"vertical {tag}  {la}", f"vertical {tag}  {lb}"], f"vert_{tag}.png", 10)
d = a[226].astype(np.float64) / np.std(a[226]) - b[226].astype(np.float64) / np.std(b[226])
print("normalized rms difference, slice 226:", np.std(d) / np.sqrt(2))
print("done", PNG)
