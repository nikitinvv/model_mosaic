import os, subprocess, sys, glob, numpy as np, h5py
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
for f in glob.glob(f"{D}/v*.h5"): os.remove(f)
v = np.random.default_rng(1).random((23, 40, 30), dtype=np.float32)
with h5py.File(f"{D}/v.h5", "w", alignment_threshold=1, alignment_interval=4096) as f:
    d = f.create_dataset("exchange/data", data=v, chunks=(1, 40, 30)); d.attrs["center"] = 5.0
S = "/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/splitvol.py"
for a in (["init", f"{D}/v.h5", "7"], ["run", f"{D}/v.h5", "7", "0", "2", "2"], ["run", f"{D}/v.h5", "7", "1", "2", "2"]):
    subprocess.run([sys.executable, "-I", S] + a, check=True, capture_output=True)
ps = sorted(glob.glob(f"{D}/v_part*.h5")); print([os.path.basename(p) for p in ps])
cat = np.concatenate([h5py.File(p, "r")["exchange/data"][:] for p in ps])
a = dict(h5py.File(ps[-1], "r")["exchange/data"].attrs)
print("identical:", np.array_equal(cat, v), "attrs:", {k: a[k] for k in ("part", "nparts", "z_start", "z_end", "center")})
