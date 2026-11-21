import sys, h5py, numpy as np
fn = sys.argv[1]
def show(name, obj):
    if isinstance(obj, h5py.Dataset) and obj.size <= 4 and not name.startswith("exchange"):
        v = obj[()]
        if isinstance(v, bytes): v = v.decode(errors="replace")
        if isinstance(v, np.ndarray) and v.dtype.kind == "S": v = [x.decode(errors="replace") for x in v.ravel()]
        print(f"{name} = {v}")
with h5py.File(fn, "r") as f:
    f.visititems(show)
    for k in ("exchange/data", "exchange/data_white", "exchange/data_dark"):
        print(k, f[k].shape, f[k].dtype)
