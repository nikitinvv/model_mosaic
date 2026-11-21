import os, subprocess, sys, numpy as np, h5py
D = sys.argv[1]; os.makedirs(D, exist_ok=True)
B = "/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/binvol.py"; P = sys.executable
rng = np.random.default_rng(0)
v = rng.random((19, 66, 70), dtype=np.float32)
with h5py.File(f"{D}/vol.h5", "w", alignment_threshold=1, alignment_interval=4096) as f:
    f.create_dataset("exchange/data", data=v, chunks=(1, 66, 70))
r = rng.integers(0, 4000, (130, 22, 34), dtype=np.uint16)
with h5py.File(f"{D}/raw.h5", "w") as f:
    f.create_dataset("exchange/data", data=r, chunks=(1, 22, 34))
    f.create_dataset("exchange/data_white", data=r[:3], chunks=(1, 22, 34))
    f.create_dataset("exchange/data_dark", data=r[:2], chunks=(1, 22, 34))
    f.create_dataset("exchange/theta", data=np.linspace(0, 360, 130))
    f.create_dataset("measurement/x", data=[1.5])
for a in (["init-rec", f"{D}/vol.h5"], ["run-rec", f"{D}/vol.h5", "0", "2", "2"], ["run-rec", f"{D}/vol.h5", "1", "2", "2"],
          ["init-raw", f"{D}/raw.h5"], ["run-raw", "0", "2", "2", f"{D}/raw.h5"], ["run-raw", "1", "2", "2", f"{D}/raw.h5"]):
    subprocess.run([P, "-I", B] + a, check=True, capture_output=True)
def ref3(v, b):
    z, y, x = (s // b * b for s in v.shape)
    return v[:z, :y, :x].reshape(z // b, b, y // b, b, x // b, b).mean((1, 3, 5))
for b in (2, 4):
    o = h5py.File(f"{D}/vol_bin{b}x{b}.h5", "r")["exchange/data"][:]
    print("rec bin", b, o.shape, "max err", float(np.abs(o - ref3(v, b)).max()))
    with h5py.File(f"{D}/raw_bin{b}x{b}.h5", "r") as f:
        o = f["exchange/data"][:]
        ref = np.rint(r[:, :22 // b * b, :34 // b * b].reshape(130, 22 // b, b, 34 // b, b).astype(np.float64).mean((2, 4)))
        print("raw bin", b, o.shape, o.dtype, "max err", int(np.abs(o.astype(int) - ref).max()),
              "white", f["exchange/data_white"].shape, "theta", f["exchange/theta"].shape, "meta", f["measurement/x"][0])
