import h5py, numpy as np
T = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank"
bad = 0
for s in range(104, 122):
    A = h5py.File(f"{T}/raw/big_sandstone_full2_{s}.h5", "r")["exchange/data"]
    for b in (2, 4):
        with h5py.File(f"{T}/raw_bin{b}x{b}/big_sandstone_full2_{s}_bin{b}x{b}.h5", "r") as f:
            d = f["exchange/data"]
            for t in (0, 4000, 9000, 13999, 18000):
                a = A[t].astype(np.float64); ny, nx = a.shape[0] // b * b, a.shape[1] // b * b
                ref = np.rint(a[:ny, :nx].reshape(ny // b, b, nx // b, b).mean((1, 3)))
                if np.abs(d[t].astype(int) - ref).max() > 0:
                    bad += 1; print("MISMATCH", s, b, t)
print("full2 binned: 18 scans x 2 binnings x 5 projections checked, mismatches:", bad)
