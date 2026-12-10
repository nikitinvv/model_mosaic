"""Angular coverage of each ring drawn as arcs around the brain slice (dense = bright solid arc, sparse = faint dashed), like the marmoset plan page."""
import sys, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
npz, out = sys.argv[1], sys.argv[2]
B, W, AX, S, M, PX = 16, 4432, 586, 3776, 150, 0.461e-3
RR = {1: (W - AX) * PX, 2: (S + W - AX) * PX, 3: (2 * S + W - AX) * PX}            # outer radius reached by ring k, mm
col = {1: "#4c78a8", 2: "#f58518", 3: "#54a24b"}
z = np.load(npz); LV = sorted(int(k) for k in z.files); th = np.deg2rad(np.arange(0, 360, 0.25)); fig, axs = plt.subplots(4, 4, figsize=(18, 18))
for L in LV:
    s = z[str(L)]; n = s.shape[0]; c = (n - 1) / 2
    m = ndi.binary_opening(s > 3e-5, iterations=3); lab, k = ndi.label(m); area = ndi.sum(m, lab, range(1, k + 1)); m = np.isin(lab, 1 + np.flatnonzero(area >= 2000))
    ys, xs = np.nonzero(m); X = (xs - c) * B; Y = (ys - c) * B
    ax = axs.flat[LV.index(L)]; e = c * B * PX; ax.imshow(s, cmap="gray", vmin=-3e-5, vmax=6e-5, extent=[-e, e, e, -e])
    for r in (1, 2, 3):
        lo = -AX + (r - 1) * S - M; hi = -AX + (r - 1) * S + W + M
        see = np.array([(((X * np.cos(t) + Y * np.sin(t)) >= lo) & ((X * np.cos(t) + Y * np.sin(t)) <= hi)).any() for t in th])
        rad = RR[r] + 0.0
        px_, py_ = rad * np.cos(th), rad * np.sin(th)
        ax.plot(px_, py_, color=col[r], lw=1.2, ls=(0, (2, 3)), alpha=0.5)                  # sparse: faint dashed
        d = np.where(see, 1.0, np.nan); ax.plot(px_ * d, py_ * d, color=col[r], lw=4.5, solid_capstyle="butt")     # dense: bright solid
    ax.set_xlim(-5.8, 5.8); ax.set_ylim(5.8, -5.8); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("L%d" % L, fontsize=11); ax.plot(0, 0, "y+", ms=9)
fig.suptitle("angular coverage per ring (arc at the ring's outer radius, position = rotation angle):  solid = dense, faint dashed = sparse;  ring 1 blue, ring 2 orange, ring 3 green;  rotation angle theta points along (cos, sin) in the slice, y down", fontsize=10)
plt.tight_layout(); plt.savefig(out, dpi=70)
