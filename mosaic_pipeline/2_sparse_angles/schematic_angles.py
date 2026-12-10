"""Schematic: which rings need how many angles, and how the sample shape changes the needed view density."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
px = 0.461e-3                               # mm
R = {1: 1.75, 2: 3.49, 3: 5.23}             # outer radius reached by each ring, mm
a, b = 3.6, 2.5                             # brain semi-axes in the slice, mm (7.2 x 5.0)
need = {k: 2 * np.pi * r / px for k, r in R.items()}; used = 20480
col = {1: "#4c78a8", 2: "#f58518", 3: "#54a24b"}
fig = plt.figure(figsize=(17, 5.6))
ax = fig.add_subplot(1, 3, 1); ax.set_aspect("equal")
for k in (3, 2, 1): ax.add_patch(Circle((0, 0), R[k], color=col[k], alpha=0.25, lw=0))
for k in R: ax.add_patch(Circle((0, 0), R[k], fill=False, ec=col[k], lw=1.5))
ax.add_patch(Ellipse((0, 0), 2 * a, 2 * b, fc="0.35", ec="k", alpha=0.8))
ax.plot(0, 0, "k+", ms=12); ax.annotate("rotation axis", (0, 0), (0.3, -0.7), color="w", fontsize=9)
for k, (dx, dy) in {1: (0.95, 1.1), 2: (2.1, 2.2), 3: (3.4, 3.5)}.items():
    ax.text(dx, dy, "ring %d\nr ≤ %.2f mm\nneeds %.0f k" % (k, R[k], need[k] / 1e3), color=col[k], fontsize=9, ha="left", fontweight="bold")
ax.set_xlim(-5.6, 5.6); ax.set_ylim(-5.6, 5.6); ax.set_xlabel("mm"); ax.set_title("top view along the rotation axis:\nwhat each ring tile must resolve")
ax = fig.add_subplot(1, 3, 2, projection="polar")
th = np.linspace(0, 2 * np.pi, 361); L = 2 * np.sqrt((a * np.cos(th)) ** 2 + (b * np.sin(th)) ** 2); rel = L / L.max()
ax.plot(th, rel, color="#e45756", lw=2); ax.fill(th, rel, color="#e45756", alpha=0.15)
ax.plot(th, np.ones_like(th), "k--", lw=1)
ax.set_rticks([0.5, 1.0]); ax.set_title("view density needed vs beam direction\n(thickness along the beam, brain %.1f x %.1f mm)\nmean %.2f of max: only ~%d%% fewer views" % (2 * a, 2 * b, rel.mean(), round(100 * (1 - rel.mean()))), fontsize=10)
ax = fig.add_subplot(1, 3, 3)
ks = [1, 2, 3]; ax.bar([k - 0.2 for k in ks], [need[k] / 1e3 for k in ks], 0.4, color=[col[k] for k in ks], label="needed (Nyquist, 360°)")
ax.bar([k + 0.2 for k in ks], [used / 1e3] * 3, 0.4, color="0.6", label="used: 20,480")
for k in ks: ax.text(k - 0.2, need[k] / 1e3 + 1, "%.0fk" % (need[k] / 1e3), ha="center", fontsize=9)
ax.axhline(2.048, color="r", ls=":", lw=1); ax.text(3.45, 4, "fillers 2,048", color="r", fontsize=8, ha="right")
ax.set_xticks(ks); ax.set_xticklabels(["ring 1", "ring 2", "ring 3"]); ax.set_ylabel("angles over 360°, thousands"); ax.legend(loc="upper left", fontsize=9)
ax.set_title("angles per ring tile: inner ring is fine,\nouter rings are undersampled")
plt.tight_layout(); plt.savefig("/data2/schematic_angles.png", dpi=90)
print({k: round(v) for k, v in need.items()}, "mean rel %.3f" % rel.mean())
