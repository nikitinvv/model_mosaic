import glob, re, sys, numpy as np, tifffile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D, PNG = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob(f"{D}/*.tiff"), key=lambda f: float(re.search(r"center([0-9]+\.?[0-9]*)\.", f).group(1)))
cs, ims = [], []
for f in fs:
    cs.append(float(re.search(r"center([0-9]+\.?[0-9]*)\.", f).group(1))); ims.append(tifffile.imread(f))
n = ims[0].shape[0]; c = n // 2
def sharp(im):
    a = im[c - n // 3:c + n // 3, c - n // 3:c + n // 3]; a = (a - a.mean()) / (a.std() + 1e-12)
    gy, gx = np.gradient(a); return np.mean(gx**2 + gy**2)
def entropy(im):
    a = im[c - n // 3:c + n // 3, c - n // 3:c + n // 3]
    h, _ = np.histogram(a, 256, range=np.percentile(ims[len(ims)//2], [0.5, 99.5])); p = h[h > 0] / h.sum()
    return -np.sum(p * np.log(p))
for cc, im in zip(cs, ims): print(f"center {cc:6.1f}  gradient-energy {sharp(im):.4f}  entropy {entropy(im):.4f}")
lo, hi = np.percentile(ims[len(ims)//2][c-n//3:c+n//3, c-n//3:c+n//3], [0.5, 99.5])
w = n // 6
fig, ax = plt.subplots(2, (len(ims) + 1) // 2, figsize=(4 * ((len(ims) + 1) // 2), 8))
for a, cc, im in zip(ax.ravel(), cs, ims):
    a.imshow(im[c - w:c + w, c - w:c + w], cmap="gray", vmin=lo, vmax=hi); a.set_title(f"axis {cc:.0f}"); a.axis("off")
fig.tight_layout(); fig.savefig(PNG, dpi=60)
