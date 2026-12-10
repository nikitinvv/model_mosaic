"""PNGs of a test slab: horizontal slices (scan 056 only / in the 056-057 overlap)
and vertical cuts through the join, binned for display."""
import sys, os, h5py, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
T = sys.argv[1]; R0 = int(sys.argv[2]); STEP = int(sys.argv[3]) if len(sys.argv) > 3 else 4432
PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "png_" + os.path.basename(T)); os.makedirs(PNG, exist_ok=True)
rp = f"{T}/rec.h5" if os.path.exists(f"{T}/rec.h5") else f"{T}/model_big1x/rec.h5"
d = h5py.File(rp, "r")["exchange/data"]
nz, n, _ = d.shape; c = n // 2; B = 4
join = STEP - R0                                   # first slab row covered by the next scan
print("rec", d.shape, "next scan starts at slab row", join)
def bn(a): return a[:a.shape[0] // B * B, :a.shape[1] // B * B].reshape(a.shape[0] // B, B, a.shape[1] // B, B).mean((1, 3))
ref = d[nz // 2]; lo, hi = np.percentile(ref[c - n // 4:c + n // 4, c - n // 4:c + n // 4], [0.5, 99.5])
for z, tag in ((max(join // 2, 0), "scan056"), (min((join + nz) // 2, nz - 1), "overlap")):
    im = d[z]
    plt.imsave(f"{PNG}/slice_{z:03d}_{tag}.png", np.clip(bn(im), lo, hi), cmap="gray", vmin=lo, vmax=hi)
    w = 1200
    plt.imsave(f"{PNG}/slice_{z:03d}_{tag}_center.png", np.clip(im[c - w:c + w, c - w:c + w], lo, hi), cmap="gray", vmin=lo, vmax=hi)
for tag, sl in (("XZ", np.s_[:, c, :]), ("YZ", np.s_[:, :, c])):
    v = d[sl]
    fig, ax = plt.subplots(2, 1, figsize=(20, 9))
    ax[0].imshow(v[:, ::B], cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=[0, n, nz, 0])
    ax[0].axhline(join, color="r", lw=0.6, ls="--"); ax[0].set_title(f"vertical {tag} through the axis (full width, binned x{B}); red: scan 057 starts (row {join})")
    w = 1500
    ax[1].imshow(v[:, c - w:c + w], cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=[c - w, c + w, nz, 0])
    ax[1].axhline(join, color="r", lw=0.6, ls="--"); ax[1].set_title("center, full resolution")
    fig.tight_layout(); fig.savefig(f"{PNG}/vert_{tag}.png", dpi=60); plt.close(fig)
print("done", PNG)
