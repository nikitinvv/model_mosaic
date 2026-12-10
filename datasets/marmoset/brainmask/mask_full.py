#!/usr/bin/env python
"""Brain-only full-resolution volume: rec.h5 x (bin-8 brain mask, interpolated
to full resolution), cropped to the container interior (bin-8 crop x 8), written
to model_big1x/rec_masked.h5 (float32, 0 outside the brain).

The output dataset is allocated but never filled: only the row spans holding
brain are written, the rest stays a file hole (reads as 0), so the file takes
far less disk than its nominal size.  Run on tomodata2 (local /data2).
  python mask_full.py [--workers 24]
"""
import argparse
import mmap
import os
import time
from multiprocessing import Pool

import h5py
import numpy as np
from scipy import ndimage as ndi

M = "/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
SRC, OUT = M + "/rec.h5", M + "/rec_masked.h5"
B = 8                                                    # mask binning
Y0_8, X0_8, NY8, NX8, NZ8 = 85, 73, 1374, 1378, 1752     # bin-8 crop (rec_bin8x8_crop/README.txt)
Z0, Y0, X0 = 0, B * Y0_8, B * X0_8
NZ, NY, NX = B * NZ8, B * NY8, B * NX8
G = {}


def init():
    with h5py.File(SRC, "r") as f:
        d = f["exchange/data"]
        G["shape"] = d.shape
    # per-slice chunk offsets (looked up; the files are not strictly back to back)
    G["hs"], G["ho"] = h5py.File(SRC, "r"), h5py.File(OUT, "r")
    G["ids"], G["ido"] = G["hs"]["exchange/data"].id, G["ho"]["exchange/data"].id
    G["fi"] = os.open(SRC, os.O_RDONLY | os.O_DIRECT)
    G["fo"] = os.open(OUT, os.O_WRONLY)
    _, ny, nx = G["shape"]
    G["mm"] = mmap.mmap(-1, ny * nx * 4)
    G["buf"] = np.frombuffer(G["mm"], np.float32).reshape(ny, nx)
    m = np.unpackbits(np.load(M + "/brain_mask_bin8_crop.npy"))[:NZ8 * NY8 * NX8]
    G["m8"] = m.reshape(NZ8, NY8, NX8)


def one(z):
    _, ny, nx = G["shape"]
    S = ny * nx * 4
    # mask: linear in z between bin-8 slices, then linear in x/y (pixel centres)
    zf = (z + 0.5) / B - 0.5
    a = int(np.clip(np.floor(zf), 0, NZ8 - 1))
    b = min(a + 1, NZ8 - 1)
    w = float(np.clip(zf - a, 0, 1))
    if not (G["m8"][a].any() or G["m8"][b].any()):
        return z, 0
    m = (1 - w) * G["m8"][a].astype(np.float32) + w * G["m8"][b].astype(np.float32)
    brain = ndi.zoom(m, B, order=1, grid_mode=True, mode="nearest") > 0.5
    if not brain.any():
        return z, 0
    # read the source slice (O_DIRECT, 64 MB pieces)
    src = G["ids"].get_chunk_info_by_coord((z, 0, 0)).byte_offset
    mv = memoryview(G["mm"])
    pos = 0
    while pos < S:
        got = os.preadv(G["fi"], [mv[pos:pos + (64 << 20)]], src + pos)
        if got <= 0:
            raise IOError(f"short read, slice {z}")
        pos += got
    v = G["buf"][Y0:Y0 + NY, X0:X0 + NX]
    # write only the brain span of each row
    out = G["ido"].get_chunk_info_by_coord((z - Z0, 0, 0)).byte_offset
    rows = np.where(brain.any(1))[0]
    written = 0
    for r in rows:
        cols = np.flatnonzero(brain[r])
        c0, c1 = cols[0], cols[-1] + 1
        seg = np.where(brain[r, c0:c1], v[r, c0:c1], 0).astype(np.float32)
        os.pwrite(G["fo"], seg.tobytes(), out + (r * NX + c0) * 4)
        written += seg.nbytes
    return z, written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=24)
    a = p.parse_args()
    t0 = time.time()
    with h5py.File(SRC, "r") as f:
        d = f["exchange/data"]
        assert d.chunks == (1,) + d.shape[1:] and d.compression is None
        attrs = dict(d.attrs)
    if not os.path.exists(OUT):
        with h5py.File(OUT, "w", alignment_threshold=1, alignment_interval=4096) as f:
            g = f.create_group("exchange")
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_chunk((1, NY, NX))
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)      # holes read as 0
            dsid = h5py.h5d.create(g.id, b"data", h5py.h5t.IEEE_F32LE,
                                   h5py.h5s.create_simple((NZ, NY, NX)), dcpl=dcpl)
            ds = h5py.Dataset(dsid)
            for k in ("center", "fbp_filter", "method", "axes"):
                if k in attrs:
                    ds.attrs[k] = attrs[k]
            ds.attrs["source"] = SRC
            ds.attrs["crop_zyx_start"] = (Z0, Y0, X0)
            ds.attrs["description"] = ("brain only: rec.h5 cropped to the container interior, "
                                       "0 outside the brain mask (bin-8 mask brain_mask_bin8_crop.npy, "
                                       "linearly interpolated to full resolution)")
    print(f"{SRC} -> {OUT}: ({NZ}, {NY}, {NX}) from z {Z0}, y {Y0}, x {X0}; "
          f"nominal {NZ * NY * NX * 4 / 1e12:.2f} TB", flush=True)
    done, total = 0, 0
    with Pool(a.workers, init) as pool:
        for z, nb in pool.imap_unordered(one, range(NZ), chunksize=4):
            done += 1
            total += nb
            if done % 500 == 0 or done == NZ:
                dt = time.time() - t0
                print(f"{done}/{NZ}  written {total / 1e12:.2f} TB  {dt / 60:.1f} min  "
                      f"eta {(NZ - done) * dt / done / 60:.1f} min", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min, {total / 1e12:.2f} TB written", flush=True)


if __name__ == "__main__":
    main()
