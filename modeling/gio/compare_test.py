import sys, h5py, numpy as np
a_dir, b_dir = sys.argv[1], sys.argv[2]
for name, sel in [("paganin.h5", np.s_[::50]), ("rec.h5", [0, 31, 63])]:
    with h5py.File(f"{a_dir}/{name}", "r") as fa, h5py.File(f"{b_dir}/{name}", "r") as fb:
        da, db = fa["exchange/data"], fb["exchange/data"]
        print(name, "shapes", da.shape, db.shape, "chunks", da.chunks, db.chunks,
              "theta equal", np.array_equal(fa["exchange/theta"][:], fb["exchange/theta"][:]))
        idx = range(da.shape[0])[sel] if isinstance(sel, slice) else sel
        maxd, maxv, nbad = 0.0, 0.0, 0
        for i in idx:
            x, y = da[i], db[i]
            dd = np.abs(x.astype(np.float64) - y)
            maxd = max(maxd, dd.max()); maxv = max(maxv, np.abs(y).max())
            nbad += int(not np.array_equal(x, y))
        print(f"  {len(idx)} slices compared: {len(idx) - nbad} bit-identical, max |diff| {maxd:.3g} (max |value| {maxv:.3g})", flush=True)
