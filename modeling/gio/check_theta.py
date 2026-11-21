import glob, os, sys, h5py, numpy as np
for fn in sorted(glob.glob(sys.argv[1])):
    try:
        with h5py.File(fn, "r") as f:
            t = f["exchange/theta"][:] if "exchange/theta" in f else None
            nt = f["exchange/data"].shape[0]
        s = "none" if t is None else f"min {t.min():.4f} max {t.max():.4f} len {len(t)}"
        print(os.path.basename(fn), "NT", nt, "theta", s, "writable" if os.access(fn, os.W_OK) else "READ-ONLY", flush=True)
    except Exception as e:
        print(os.path.basename(fn), "ERROR", e)
