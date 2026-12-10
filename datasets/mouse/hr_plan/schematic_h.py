"""Horizontal-only schematic of the ring layout (no vertical): radius from the rotation axis."""
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
px = 0.456e-3; W = 4432; AX = 600; OV = 613; STEP = W - OV; A0 = 1812 + 0.2 / px; RB = 5.08
fig, (a, b) = plt.subplots(2, 1, figsize=(11, 8), gridspec_kw=dict(height_ratios=[1.25, 1]), sharex=True)
cm = ["C0", "C1", "C2"]
# top view: brain cross-section (max radius) around the axis; detector looks along the page, sees x only
a.add_patch(Circle((0, 0), RB, fc="0.88", ec="k")); a.plot(0, 0, "r+", ms=14, mew=2)
a.add_patch(Circle((0, 0), RB, fill=False, ec="k", ls="--")); a.text(0.1, 0.25, "rotation axis", color="r", fontsize=9)
a.annotate("", xy=(RB, -1.0), xytext=(0, -1.0), arrowprops=dict(arrowstyle="<->")); a.text(RB / 2, -1.5, "brain radius up to ~%.1f mm" % RB, ha="center")
a.set_ylim(-RB - .3, RB + .3); a.set_aspect("equal"); a.set_yticks([]); a.set_title("top view: sample rotates about the axis (360° scans), detector sees only x")
# ring coverage: radius range seen by ring k
for k in range(3):
    lo = (-AX + k * STEP) * px; hi = (W - 1 - AX + k * STEP) * px
    b.add_patch(Rectangle((lo, 2 - k - 0.35), hi - lo, 0.7, fc=cm[k], alpha=0.35, ec=cm[k]))
    X = (A0 - AX + k * STEP) * px
    b.text((lo + hi) / 2, 2 - k, "ring %d   X = %.3f mm   axis at col %d" % (k + 1, X, AX - k * STEP), ha="center", va="center", fontsize=9)
    if k:
        o0 = (W - 1 - AX + (k - 1) * STEP - OV) * px; o1 = (W - 1 - AX + (k - 1) * STEP) * px
        b.add_patch(Rectangle((o0, 2 - k - 0.45), o1 - o0, 1.9, fc="none", ec="k", ls=":"))
        b.text((o0 + o1) / 2, 2 - k + 1.52, "overlap %d px\n%.2f mm" % (OV, OV * px), ha="center", fontsize=8)
    b.text(hi, 2 - k - 0.5, "%.2f" % hi, ha="center", fontsize=8)
b.axvline(0, color="r", lw=1.5); b.axvspan(-0.274, 0, color="r", alpha=0.08); b.text(-0.12, -1.1, "600 px\nbeyond axis", color="r", fontsize=8, ha="center")
b.axvline(RB, color="k", ls="--"); b.set_ylim(-1.5, 3.2); b.set_yticks([]); b.set_xlabel("radius from rotation axis (mm); ring k covers [left edge, right edge] of its frame")
b.set_xlim(-1, 6); plt.tight_layout(); plt.savefig("schematic_h.png", dpi=80)
print("ring coverage (mm):", [(round((-AX + k * STEP) * px, 3), round((W - 1 - AX + k * STEP) * px, 3)) for k in range(3)])
