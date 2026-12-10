"""Ring strips over the brain slice at several rotation angles (the strip is the band of the sample the detector sees)."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
npz, out = sys.argv[1], sys.argv[2]
B, W, AX, S, M, PX = 16, 4432, 586, 3776, 150, 0.461e-3
z = np.load(npz); levels = (2, 5, 8); angles = (0, 45, 90, 135, 180, 270)
fig, axs = plt.subplots(len(levels), len(angles), figsize=(19, 10.5))
for i, L in enumerate(levels):
    s = z[str(L)]; n = s.shape[0]; c = (n - 1) / 2
    m = ndi.binary_opening(s > 3e-5, iterations=3); lab, k = ndi.label(m); area = ndi.sum(m, lab, range(1, k + 1)); m = np.isin(lab, 1 + np.flatnonzero(area >= 2000))
    yy, xx = np.indices(s.shape); X = (xx - c) * B; Y = (yy - c) * B; ext = [-c * B * PX, c * B * PX, c * B * PX, -c * B * PX]
    for j, a in enumerate(angles):
        t = np.deg2rad(a); u = X * np.cos(t) + Y * np.sin(t); ax = axs[i, j]
        ax.imshow(s, cmap="gray", vmin=-3e-5, vmax=6e-5, extent=ext)
        state = []
        for r, col in ((2, "#f58518"), (3, "#54a24b")):
            lo = -AX + (r - 1) * S - M; hi = -AX + (r - 1) * S + W + M; band = (u >= lo) & (u <= hi)
            ax.imshow(np.where(band, 1.0, np.nan), cmap=matplotlib.colors.ListedColormap([col]), alpha=0.35, extent=ext, vmin=0, vmax=1)
            state.append("r%d %s" % (r, "DENSE" if (band & m).any() else "sparse"))
        ax.contour(m, [0.5], colors="r", linewidths=0.6, extent=[ext[0], ext[1], ext[3], ext[2]], origin="upper")
        ax.set_xlim(-6, 6); ax.set_ylim(6, -6); ax.set_title("L%d  theta %d deg:  %s" % (L, a, ", ".join(state)), fontsize=9); ax.set_xticks([]); ax.set_yticks([])
        ax.plot(0, 0, "y+", ms=8)
fig.suptitle("what each ring strip sees: ring 2 orange, ring 3 green, brain outlined red, rotation axis +  (strip normal at the angle shown, 12 x 12 mm view)", fontsize=11)
plt.tight_layout(); plt.savefig(out, dpi=75)
