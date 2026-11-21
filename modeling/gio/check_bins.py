import h5py, numpy as np
T = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank"
R = h5py.File(f"{T}/rec12.h5", "r")["exchange/data"]
for b, zs in ((2, (3000, 10215, 20000)), (4, (1500, 5107, 10000))):
    O = h5py.File(f"{T}/rec12_bin{b}x{b}.h5", "r")["exchange/data"]
    for k in zs:
        y0, x0 = 5000 // b * b, 9000 // b * b                      # a 64x64 output patch
        blk = R[k * b:(k + 1) * b, y0:y0 + 64 * b, x0:x0 + 64 * b].astype(np.float64)
        ref = blk.reshape(b, 64, b, 64, b).mean((0, 2, 4))
        out = O[k, y0 // b:y0 // b + 64, x0 // b:x0 // b + 64]
        print(f"rec12 bin{b} slice {k}: max |diff| {np.abs(out - ref).max():.2e} (values ~{np.abs(ref).mean():.1e}), "
              f"empty={not out.any()}")
for s in ("082", "093", "103"):
    A = h5py.File(f"{T}/big_sandstone_full_{s}.h5", "r")
    for b in (2, 4):
        with h5py.File(f"{T}/big_sandstone_full_{s}_bin{b}x{b}.h5", "r") as f:
            for t in (0, 9000, 18000):
                a = A["exchange/data"][t].astype(np.float64)
                ny, nx = a.shape[0] // b * b, a.shape[1] // b * b
                ref = np.rint(a[:ny, :nx].reshape(ny // b, b, nx // b, b).mean((1, 3)))
                d = np.abs(f["exchange/data"][t].astype(int) - ref).max()
                if d > 0: print("MISMATCH", s, b, t, d)
            ok = (f["exchange/data"].shape[0] == 18001 and np.allclose(f["exchange/theta"][:], A["exchange/theta"][:])
                  and "measurement" in f and f["exchange/data_white"].shape[0] == A["exchange/data_white"].shape[0])
            print(f"raw {s} bin{b}: shape {f['exchange/data'].shape}, theta/meta/flats ok={ok}")
