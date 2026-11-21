"""Acquisition summary over all scans of a series: start/end dates, rotation
speed, exposure, sizes."""
import sys, glob, os, h5py, numpy as np
from datetime import datetime
def g(f, k):
    if k not in f: return None
    v = f[k][()]
    v = v[0] if isinstance(v, np.ndarray) and v.size else v
    return v.decode() if isinstance(v, bytes) else v
for pat in sys.argv[1:]:
    fs = sorted(glob.glob(pat))
    st, en, tot, info = [], [], 0, None
    for fn in fs:
        with h5py.File(fn, "r") as f:
            if f["exchange/data"].shape[0] < 1000: continue
            s, e = g(f, "process/acquisition/start_date"), g(f, "process/acquisition/end_date")
            st.append(datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")); en.append(datetime.strptime(e, "%Y-%m-%dT%H:%M:%S%z"))
            tot += os.path.getsize(fn)
            if info is None:
                info = {k: g(f, k) for k in ("process/acquisition/rotation/speed", "process/acquisition/rotation/num_angles",
                        "process/acquisition/flat_fields/flat_exposure_time", "process/acquisition/rotation/range",
                        "measurement/instrument/sample_motor_stack/detector_distance")}
                info["shape"] = f["exchange/data"].shape; info["dtype"] = str(f["exchange/data"].dtype)
                for k in f["process/acquisition"].keys(): pass
    durs = [(e - s).total_seconds() for s, e in zip(st, en)]
    print(os.path.basename(pat), f"{len(st)} scans; first start {min(st)}, last end {max(en)}; "
          f"total wall {(max(en) - min(st)).total_seconds() / 3600:.2f} h; per scan {np.mean(durs) / 60:.1f} min "
          f"(sum {sum(durs) / 3600:.2f} h); raw {tot / 1e12:.2f} TB; {info}")
