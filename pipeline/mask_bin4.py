"""Brain-only bin4 volume: bin4.h5 x brain mask (made on bin32, upsampled x8 linearly), cropped to the
brain's bounding box, 0 outside the brain.  Only the row spans holding brain are written; the rest of the
output stays a file hole (reads as 0).  Many ranks, restartable (marker per finished slice).
  python mask_bin4.py create BIN4 MASK32.npy OUT       (once)
  mpiexec ... python mask_bin4.py run BIN4 MASK32.npy OUT   (rank = PMI_RANK)"""
import argparse
import os
import time

import h5py
import numpy as np
from scipy import ndimage as ndi

from bin_rec import info

B = 8                                       # mask32 voxel = B bin4 voxels
MARGIN = 2                                  # mask32 voxels of zeros kept around the brain


def bbox(m):
    lo, hi = [], []
    for ax in range(3):
        other = tuple(i for i in range(3) if i != ax)
        idx = np.flatnonzero(m.any(other))
        lo.append(max(int(idx[0]) - MARGIN, 0)); hi.append(min(int(idx[-1]) + 1 + MARGIN, m.shape[ax]))
    return np.array(lo), np.array(hi)


def create(a):
    m = np.load(a.mask, mmap_mode="r")
    lo, hi = bbox(m)
    shape = tuple(int(B * (h - l)) for l, h in zip(lo, hi))
    if os.path.exists(a.out):
        assert info(a.out)[0] == shape, f"{a.out} exists with another shape"
    else:
        import gio_h5
        gio_h5.wide_stripe(a.out)
        with h5py.File(a.out, "w", alignment_threshold=1, alignment_interval=4096) as f:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_layout(h5py.h5d.CONTIGUOUS)
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)               # holes read as 0
            g = f.create_group("exchange")
            ds = h5py.Dataset(h5py.h5d.create(g.id, b"data", h5py.h5t.IEEE_F32LE, h5py.h5s.create_simple(shape), dcpl=dcpl))
            ds.attrs["source"] = a.bin4
            ds.attrs["crop_zyx_start_bin4"] = (B * lo).astype(np.int64)
            ds.attrs["mask"] = a.mask
            ds.attrs["axes"] = "z:y:x"
            ds.attrs["description"] = "brain only, 0 outside the brain mask; bin4 voxels (4 x 0.4596 um)"
    os.makedirs(a.out + ".done", exist_ok=True)
    print(f"{a.out}: {shape} nominal {np.prod(shape) * 4 / 1e12:.2f} TB, crop start (bin4) {B * lo}", flush=True)


def run(a):
    rank, size = int(os.environ.get("PMI_RANK", 0)), int(os.environ.get("PMI_SIZE", 1))
    (NZ, NY, NX), soff = info(a.bin4)
    (nz, ny, nx), ooff = info(a.out)
    z0, y0, x0 = (int(v) for v in h5py.File(a.out, "r")["exchange/data"].attrs["crop_zyx_start_bin4"])
    m32 = np.load(a.mask, mmap_mode="r")
    l0 = (z0 // B, y0 // B, x0 // B)
    mc = m32[l0[0]:l0[0] + nz // B, l0[1]:l0[1] + ny // B, l0[2]:l0[2] + nx // B]      # cropped mask32 (page cache shared per node)
    fd, fo = os.open(a.bin4, os.O_RDONLY), os.open(a.out, os.O_WRONLY)
    t0, n, written = time.time(), 0, 0
    ks = range(rank, nz, size) if a.only is None else range(a.only[0] + rank, a.only[1], size)
    for k in ks:
        marker = f"{a.out}.done/{k}"
        if os.path.exists(marker):
            continue
        zf = (k + 0.5) / B - 0.5                              # mask: linear in z between mask32 slices, then in y, x
        i0 = int(np.clip(np.floor(zf), 0, mc.shape[0] - 1)); i1 = min(i0 + 1, mc.shape[0] - 1)
        w = float(np.clip(zf - i0, 0, 1))
        if mc[i0].any() or mc[i1].any():
            m = (1 - w) * mc[i0].astype(np.float32) + w * mc[i1].astype(np.float32)
            brain = ndi.zoom(m, B, order=1, grid_mode=True, mode="nearest") > 0.5
            rows = np.flatnonzero(brain.any(1))
            if len(rows):
                r0, r1 = rows[0], rows[-1] + 1                 # read only the rows holding brain (contiguous)
                buf = np.empty((r1 - r0, NX), np.float32)
                mv, pos, base = memoryview(buf).cast("B"), 0, soff + (((z0 + k) * NY + y0 + r0) * NX) * 4
                while pos < len(mv):
                    r = os.preadv(fd, [mv[pos:pos + (256 << 20)]], base + pos)
                    if r <= 0:
                        raise IOError(f"short read, slice {z0 + k}")
                    pos += r
                v = buf[:, x0:x0 + nx]
                for r in rows:
                    cols = np.flatnonzero(brain[r])
                    c0, c1 = cols[0], cols[-1] + 1
                    seg = np.where(brain[r, c0:c1], v[r - r0, c0:c1], 0).astype(np.float32)
                    os.pwrite(fo, seg.tobytes(), ooff + (k * ny * nx + r * nx + c0) * 4)
                    written += seg.nbytes
        open(marker, "w").close()
        n += 1
        if rank == 0 and n % 5 == 0:
            print(f"rank 0: {n} slices, {(time.time() - t0) / n:.1f} s each, slice {k}/{nz}", flush=True)
    print(f"rank {rank} done: {n} slices, {written / 1e9:.1f} GB, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["create", "run"])
    p.add_argument("bin4")
    p.add_argument("mask")
    p.add_argument("out")
    p.add_argument("--only", type=int, nargs=2, help="output slices K0 K1 only (tests)")
    a = p.parse_args()
    create(a) if a.mode == "create" else run(a)
