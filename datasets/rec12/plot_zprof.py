import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/data2/19BM/2026-11-Boyer-1026094_rec/rec12"
a = np.load(f"{R}/zprof_full.npy"); b = np.load(f"{R}/zprof_full2.npy"); DZ = 21173.5
fig, ax = plt.subplots(3, 1, figsize=(22, 14), sharex=True)
for t, lab in ((a, "full"), (b, "full2")):
    z = t[:, 0] + (DZ if lab == "full2" else 0)
    ax[0].plot(z, t[:, 1], label=lab); ax[1].plot(z, t[:, 2], label=lab)
    ax[2].plot(z, t[:, 3], label=lab + " p5"); ax[2].plot(z, t[:, 5], label=lab + " p95")
for k in range(12):                                   # full scan heights (rows)
    for x_ in ax: x_.axvline(k * 2117.3, color="gray", lw=0.4)
for k in range(10):
    for x_ in ax: x_.axvline(DZ + k * 2117.2, color="orange", lw=0.4, ls="--")
ax[0].set_ylabel("mean (cylinder core)"); ax[1].set_ylabel("std"); ax[2].set_ylabel("p5 / p95")
for x_ in ax: x_.legend(); x_.grid(alpha=.3)
ax[2].set_xlabel("slice in rec12 frame (full's rows); gray: full scan heights, orange: full2 heights")
plt.tight_layout(); plt.savefig("/home/beams2/VNIKITIN/mosaic_modeling/datasets/rec12/zprofile.png", dpi=45)
ov_a = a[a[:, 0] >= DZ]; ov_b = b[b[:, 0] + DZ <= a[-1, 0]]
print("overlap: full mean %.4e std %.4e | full2 mean %.4e std %.4e" % (ov_a[:, 1].mean(), ov_a[:, 2].mean(), ov_b[:, 1].mean(), ov_b[:, 2].mean()))
for name, t, off in (("full", a, 0), ("full2", b, DZ)):
    h = ((t[:, 0]) // 2117.3).astype(int)
    print(name, "per scan height: mean", " ".join(f"{t[h == k, 1].mean():.3e}" for k in range(h.max() + 1)))
    print(name, "                 std ", " ".join(f"{t[h == k, 2].mean():.3e}" for k in range(h.max() + 1)))
