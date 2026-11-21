"""Write theta = linspace(T0, T1, NT) into raw scans whose exchange/theta is
all zeros and NT matches.  python set_theta.py NT T0 T1 FILE..."""
import sys, os, h5py, numpy as np
nt, t0, t1 = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
th = np.linspace(t0, t1, nt).astype(np.float32)
for fn in sys.argv[4:]:
    with h5py.File(fn, "r+") as f:
        d = f["exchange/theta"]
        if f["exchange/data"].shape[0] != nt or d.shape != (nt,):
            print(os.path.basename(fn), "skip: NT", f["exchange/data"].shape[0]); continue
        if np.any(d[:] != 0):
            print(os.path.basename(fn), "skip: theta not zeros", d[0], d[-1]); continue
        d[:] = th
        d.attrs["note"] = f"angles written 2026-11-10 (file stored zeros): linspace({t0}, {t1}, {nt})"
    with h5py.File(fn, "r") as f:
        t = f["exchange/theta"][:]
    print(os.path.basename(fn), "theta", t[0], t[1], t[-1], flush=True)
