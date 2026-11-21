"""Copy of a raw scan with real angles, by reference: a small h5 whose groups and
datasets are external links into the (read-only) raw file, except
exchange/theta = linspace(T0, T1, NT).
  python add_theta.py RAW.h5 OUT.h5 [T0 T1]"""
import sys, h5py, numpy as np
raw, out = sys.argv[1], sys.argv[2]
t0, t1 = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (0.0, 359.9118)
with h5py.File(raw, "r") as r, h5py.File(out, "w") as o:
    for k in r:
        if k != "exchange":
            o[k] = h5py.ExternalLink(raw, "/" + k)
    g = o.create_group("exchange")
    for k in r["exchange"]:
        if k != "theta":
            g[k] = h5py.ExternalLink(raw, "/exchange/" + k)
    nt = r["exchange/data"].shape[0]
    th = g.create_dataset("theta", data=np.linspace(t0, t1, nt).astype(np.float32))
    th.attrs["units"] = "degrees"
with h5py.File(out, "r") as o:
    print(out, {k: o["exchange"][k].shape for k in o["exchange"]},
          "theta", o["exchange/theta"][[0, 1, -1]])
