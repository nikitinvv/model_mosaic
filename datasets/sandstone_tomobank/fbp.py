#!/usr/bin/env python
"""Step 3: filtered back-projection of the Paganin projections, on one GPU,
with tomocupy's Fourier-based method (FourierRec): the filter is edge-padded
to 4N and slices go through the GPU in pairs.  The fold put the rotation axis
at column N/2.  Widths N >= 16384 (unbinned data) exceed FourierRec's 32-bit
grid; then tomocupy1d's FBP1D is used if it is installed.

Input OUT/paganin.h5, output OUT/rec.h5 (NZ, N, N) float32, one chunk per
slice; only the real (not padded) rows.  Rerunning continues where it stopped.

  python fbp.py --out OUT
"""
import argparse
import json
import os
import time

import cupy as cp
import h5py
import numpy as np
from tomocupy.reconstruction.fbp_filter import FBPFilter
from tomocupy.reconstruction.fourierrec import FourierRec


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--filter", default="ramp")
    a = p.parse_args()
    fs = h5py.File(f"{a.out}/paganin.h5", "r")
    ds = fs["exchange/data"]
    NT, NZP, N = ds.shape
    theta = fs["exchange/theta"][:].astype(np.float64) / 180 * np.pi
    NZ = int(ds.attrs["real_rows"])
    zc = ds.chunks[1]
    center = N / 2
    dst, state = f"{a.out}/rec.h5", f"{a.out}/rec.done.json"
    if not os.path.exists(dst):
        with h5py.File(dst, "w") as f:
            d = f.create_dataset("exchange/data", (NZ, N, N), "f4", chunks=(1, N, N))
            for k, v in ds.attrs.items():
                d.attrs[k] = v
            d.attrs.update(fbp_filter=a.filter, center=center, axes="z:y:x",
                           content="reconstruction (Paganin + FBP)")
        json.dump([], open(state, "w"))
    done = set(json.load(open(state)))
    nzs = 2                                       # slices per FourierRec call
    use_1d = 2 * (2 * N) ** 2 >= 2**31
    print(f"fbp: {NT} angles, {NZ} slices of {N} x {N}, filter {a.filter}, "
          f"{'tomocupy1d FBP1D' if use_1d else 'tomocupy FourierRec'}", flush=True)
    stream = cp.cuda.get_current_stream()
    if use_1d:
        from tomocupy1d.stream.fbp1d import FBP1D
        fbp1d = FBP1D(N, NT, theta.astype(np.float32), center, a.filter)
    else:
        ne = 4 * N
        rec = FourierRec(N, NT, nzs, cp.asarray(theta.astype(np.float32)), "float32")
        fp = min(NT, 1024)                        # angles per filter call
        flt = FBPFilter(ne, fp, 1, "float32")
        t_ = cp.fft.rfftfreq(ne).astype("float32")
        w = (flt.calc_filter(a.filter) * cp.exp(-2 * cp.complex64(cp.pi * 1j) * (-center + N / 2) * t_))[None]
        pad = ne // 2 - N // 2
        tmp = cp.zeros((1, fp, ne), cp.float32)
        sino = cp.zeros((nzs, NT, N), cp.float32)
        obj = cp.zeros((nzs, N, N), cp.float32)
    t0 = time.time()
    with h5py.File(dst, "r+") as fo:
        do = fo["exchange/data"]
        for b0 in range(0, NZ, zc):
            if b0 in done:
                continue
            b1 = min(b0 + zc, NZ)
            block = ds[:, b0:b1, :]                # (NT, rows, N)
            out = np.empty((b1 - b0, N, N), np.float32)
            for z0 in range(0, b1 - b0, nzs):
                z1 = min(z0 + nzs, b1 - b0)
                if use_1d:
                    fbp1d.backproject(block[:, z0:z1], np.zeros(z1 - z0, np.float32), out[z0:z1])
                    continue
                sino[:] = 0
                sino[:z1 - z0] = cp.asarray(block[:, z0:z1]).swapaxes(0, 1)
                for k in range(z1 - z0):          # tomocupy fbp_filter_center
                    for p0 in range(0, NT, fp):
                        p1 = min(p0 + fp, NT)
                        dk = sino[k:k + 1, p0:p1]
                        tb = tmp[:, :p1 - p0]
                        tb[:, :, pad:pad + N] = dk
                        tb[:, :, :pad] = dk[:, :, :1]
                        tb[:, :, pad + N:] = dk[:, :, -1:]
                        tmp[:, p1 - p0:] = 0
                        flt.filter(tmp, w, stream)
                        dk[:] = tb[:, :, pad:pad + N]
                obj[:] = 0
                rec.backprojection(obj, sino, stream)
                out[z0:z1] = obj[:z1 - z0].get()
            do[b0:b1] = out
            done.add(b0)
            json.dump(sorted(done), open(state, "w"))
            print(f"  slices [{b0},{b1}) of {NZ}  {(time.time() - t0) / 60:.1f} min", flush=True)
    os.remove(state)
    print(f"done -> {dst}", flush=True)


if __name__ == "__main__":
    main()
