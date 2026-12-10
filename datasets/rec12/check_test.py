import h5py, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
AN = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis"
T = h5py.File(f"{AN}/tmp/rec12_test.h5", "r")["exchange/data"]
A = h5py.File(f"{AN}/big_sandstone_full_082_103_stitched/rec.h5", "r")["exchange/data"]
B = h5py.File(f"{AN}/big_sandstone_full2_104_121_stitched/rec.h5", "r")["exchange/data"]
z = 21550                                  # before the blend: pure A (normalised)
t = T[z]; a = A[z]
ta = t[2:2 + 20850, 266:266 + 20850]
m = (ta != 0)
c = np.corrcoef(ta[m][::97], a[m][::97])[0, 1]
print("slice", z, "rec12 vs full: corr", round(c, 6), "rec12 mean/std in core", ta[m].mean(), ta[m].std(), "| full", a[m].mean(), a[m].std())
z = 21700                                  # in the blend: compare with A and B
t = T[z]; a = A[z]; b = B[z - 21173]
ta = t[2:2 + 20850, 266:266 + 20850]; tb = t[0:20852, 0:20852]
m = ta != 0
print("slice", z, "corr with full", round(np.corrcoef(ta[m][::97], a[m][::97])[0, 1], 4),
      "with full2", round(np.corrcoef(tb[tb != 0][::97], b[tb != 0][::97])[0, 1], 4))
# vertical section through the test slab, centre row
sec = np.stack([T[k, 10426, ::4] for k in range(21500, 21800, 2)])
fig, ax = plt.subplots(1, 1, figsize=(26, 6))
lo, hi = np.percentile(sec[sec != 0], [1, 99.5])
ax.imshow(sec, cmap="gray", vmin=lo, vmax=hi, aspect="auto", extent=[0, 21116, 21800, 21500])
ax.axhline(21573, color="r", lw=0.6); ax.set_title("rec12 test XZ (row 10426), blend starts at red line")
plt.tight_layout(); plt.savefig("/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12/check_test.png", dpi=40)
