"""Projection at one angle for all scans, side by side (binned 8)."""
import sys, h5py, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = "/data2/2BM/2026-11-Shoffstall-1022825/test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_"
i = int(sys.argv[1]) if len(sys.argv) > 1 else 0
S = ["056", "057", "058", "059", "060"]
fig, ax = plt.subplots(1, 5, figsize=(25, 8))
for a, s in zip(ax, S):
    f = h5py.File(D + s + "_fixed.h5", "r")
    dk = f["exchange/data_dark"][:, ::8, ::8].astype("float32").mean(0)
    fl = f["exchange/data_white"][:20, ::8, ::8].astype("float32").mean(0) - dk
    p = -np.log(np.clip((f["exchange/data"][i, ::8, ::8].astype("float32") - dk) / fl, 1e-3, None))
    y = f["measurement/instrument/sample_motor_stack/setup/y"][()].ravel()[0]
    a.imshow(p, cmap="gray", vmin=np.percentile(p, 1), vmax=np.percentile(p, 99))
    a.set_title(f"{s} proj {i}, stage y={y}")
fig.tight_layout(); fig.savefig(f"/home/beams2/VNIKITIN/mosaic_modeling/datasets/shoffstall_OsO4/proj{i}_scans.png", dpi=50)
