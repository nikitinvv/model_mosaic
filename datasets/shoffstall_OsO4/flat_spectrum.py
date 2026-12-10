"""Eigen-spectrum of the flats of all scans together (own 20 of each, minus its dark)."""
import sys, h5py, numpy as np
sys.path.insert(0, "/home/beams2/VNIKITIN/mosaic_modeling/modeling")
D = "/gdata/dm/2BM/2026-10/2026-10-Nikitin-0/data/Shoffstall_OsO4_mosaic/test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_"
Fs = []
for s in ["056", "057", "058", "059", "060"]:
    with h5py.File(D + s + "_fixed.h5", "r") as f:
        dk = f["exchange/data_dark"][:, ::2, ::2].astype(np.float32).mean(0)
        Fs.append(f["exchange/data_white"][:20, ::2, ::2].astype(np.float32) - dk)
F = np.concatenate(Fs); nf = F.shape[0]
X = (F - F.mean(0)).reshape(nf, -1).astype(np.float64)
ev, U = np.linalg.eigh(X @ X.T); ev, U = ev[::-1], U[:, ::-1]
print("relative spectrum:", np.round(ev[:16] / ev[0], 4))
noise = np.median(ev[20:60])
print("noise floor (median of modes 20-60):", round(noise / ev[0], 5), " modes > 3x noise:", int(np.sum(ev > 3 * noise)))
for k in range(6):   # which scans each mode separates: mean coefficient per scan
    c = U[:, k] * np.sqrt(ev[k]); print(f"mode {k}: mean coeff per scan", np.round([c[i*20:(i+1)*20].mean() / np.abs(c).max() for i in range(5)], 2))
