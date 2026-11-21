#!/usr/bin/env python
"""Step 2: Paganin phase retrieval of the stitched projections, on one GPU.

Per projection (tomocupy's paganin_filter + minus_log):
    edge-pad to the next power of 2 of (size + pi * lambda * z / pixel^2)
    H(kx, ky) = alpha / (lambda z (kx^2 + ky^2) / (4 pi) + alpha)
    out = -log(F^-1[H F(I)])        (cropped back)

Input OUT/stitched.h5, output OUT/paganin.h5 (same shape and chunks).
Rerunning continues where it stopped.

  python paganin.py --out OUT
"""
import argparse
import json
import os
import time

import cupy as cp
import h5py
import numpy as np

import params


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True)
    p.add_argument("--alpha", type=float, default=params.ALPHA)
    a = p.parse_args()
    src, dst, state = f"{a.out}/stitched.h5", f"{a.out}/paganin.h5", f"{a.out}/paganin.done.json"
    fs = h5py.File(src, "r")
    ds = fs["exchange/data"]
    NT, NZ, N = ds.shape
    CT = ds.chunks[0]
    pixel = float(ds.attrs["pixel"])
    lam = 1.24e-9 / params.ENERGY                   # m (keV -> m)
    pad = int(np.ceil(np.pi * lam * params.DISTANCE / pixel**2))
    NZP, NP = (int(2 ** np.ceil(np.log2(n + pad))) for n in (NZ, N))
    pz, px = (NZP - NZ) // 2, (NP - N) // 2
    ky = cp.fft.fftfreq(NZP, d=pixel).astype(cp.float32)
    kx = cp.fft.rfftfreq(NP, d=pixel).astype(cp.float32)
    w2 = ky[:, None] ** 2 + kx[None, :] ** 2
    H = (a.alpha / (lam * params.DISTANCE / (4 * np.pi) * w2 + a.alpha)).astype(cp.float32)
    del w2
    print(f"paganin: {NT} projections {NZ} x {N}, padded to {NZP} x {NP}, pixel {pixel * 1e6:.3f} um, "
          f"alpha {a.alpha}", flush=True)
    if not os.path.exists(dst):
        with h5py.File(dst, "w") as f:
            d = f.create_dataset("exchange/data", ds.shape, "f4", chunks=ds.chunks)
            f.create_dataset("exchange/theta", data=fs["exchange/theta"][:])
            for k, v in ds.attrs.items():
                d.attrs[k] = v
            d.attrs.update(paganin_alpha=a.alpha, energy_kev=params.ENERGY, distance_m=params.DISTANCE,
                           content="-log(Paganin(transmission))")
        json.dump([], open(state, "w"))
    done = set(json.load(open(state)))
    t0 = time.time()
    with h5py.File(dst, "r+") as fo:
        do = fo["exchange/data"]
        for t in range(0, NT, CT):
            if t in done:
                continue
            batch = ds[t:t + CT]
            for i in range(batch.shape[0]):
                x = cp.pad(cp.asarray(batch[i]), ((pz, NZP - NZ - pz), (px, NP - N - px)), mode="edge")
                x = cp.fft.irfft2(cp.fft.rfft2(x) * H, s=(NZP, NP))[pz:pz + NZ, px:px + N]
                batch[i] = (-cp.log(cp.clip(x, 1e-6, None))).get()
                del x
            do[t:t + CT] = batch
            done.add(t)
            if len(done) % 20 == 0 or t + CT >= NT:
                json.dump(sorted(done), open(state, "w"))
                k = len(done) * CT
                print(f"  {min(k, NT)}/{NT} projections  {(time.time() - t0) / 60:.1f} min", flush=True)
    os.remove(state)
    print(f"done -> {dst}", flush=True)


if __name__ == "__main__":
    main()
