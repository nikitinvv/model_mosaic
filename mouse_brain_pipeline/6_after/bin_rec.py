"""Bin a big contiguous float32 HDF5 volume by B in z, y and x (mean); many ranks, restartable.
  python bin_rec.py create SRC OUT --bin B        (once: output file + marker folder OUT.done)
  mpiexec ... python bin_rec.py run SRC OUT --bin B   (rank = PMI_RANK; skips slices that have a marker)
Output (nz//B, ny//B, nx//B) float32, contiguous.  Input rows are read in bands of --band rows
(a multiple of B and 16, so reads are page aligned: O_DIRECT where the file system allows it)."""
import argparse
import mmap
import os
import sys
import time

import h5py
import numpy as np

PAGE = 4096


def info(fn, tries=30):
    for i in range(tries):                 # a file just written on another node can briefly look truncated
        try:
            with h5py.File(fn, "r") as f:
                d = f["exchange/data"]
                off = d.id.get_offset()
                assert off is not None, f"{fn}: dataset is not contiguous"
                return d.shape, off
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(2)


def create(a):
    (nz, ny, nx), _ = info(a.src)
    B = a.bin
    shape = (nz // B, ny // B, nx // B)
    if os.path.exists(a.out):
        assert info(a.out)[0] == shape, f"{a.out} exists with another shape"
    else:
        import gio_h5
        gio_h5.wide_stripe(a.out)
        with h5py.File(a.out, "w", alignment_threshold=1, alignment_interval=4096) as f:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_layout(h5py.h5d.CONTIGUOUS)
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            g = f.create_group("exchange")
            ds = h5py.Dataset(h5py.h5d.create(g.id, b"data", h5py.h5t.IEEE_F32LE, h5py.h5s.create_simple(shape), dcpl=dcpl))
            ds.attrs["source"] = a.src
            ds.attrs["bin"] = B
            ds.attrs["axes"] = "z:y:x"
    os.makedirs(a.out + ".done", exist_ok=True)
    print(f"{a.out}: {shape} = {np.prod(shape) * 4 / 1e12:.2f} TB", flush=True)


def pread_full(fd, mv, pos):
    got = 0
    while got < len(mv):
        r = os.preadv(fd, [mv[got:]], pos + got)
        if r <= 0:
            raise IOError(f"short read at {pos + got}")
        got += r
    return got


def run(a):
    rank, size = int(os.environ.get("PMI_RANK", 0)), int(os.environ.get("PMI_SIZE", 1))
    (nz, ny, nx), soff = info(a.src)
    (oz, oy, ox), ooff = info(a.out)
    B, band = a.bin, a.band
    assert band % B == 0 and band % 16 == 0 and (oz, oy, ox) == (nz // B, ny // B, nx // B)
    fd = os.open(a.src, os.O_RDONLY)
    try:
        fdd = os.open(a.src, os.O_RDONLY | os.O_DIRECT)
    except OSError:
        fdd = None
    fo = os.open(a.out, os.O_WRONLY)
    mm = mmap.mmap(-1, B * band * nx * 4)                      # page aligned
    inb = np.frombuffer(mm, np.float32).reshape(B, band, nx)
    mv = memoryview(mm)
    out = np.empty((oy, ox), np.float32)
    slices = range(rank, oz, size) if a.only is None else range(a.only[0] + rank, a.only[1], size)
    t0, n = time.time(), 0
    for k in slices:
        marker = f"{a.out}.done/{k}"
        if os.path.exists(marker):
            continue
        for y0 in range(0, oy * B, band):
            rows = min(band, oy * B - y0)
            for j in range(B):
                pos = soff + (((k * B + j) * ny) + y0) * nx * 4
                piece = mv[j * band * nx * 4:(j * band + rows) * nx * 4]
                done = 0
                if fdd is not None and pos % PAGE == 0 and len(piece) % PAGE == 0:
                    try:
                        done = pread_full(fdd, piece, pos)
                    except OSError:                              # e.g. refused: buffered
                        done = 0
                if not done:
                    pread_full(fd, piece, pos)
            s = inb[:, :rows, :ox * B].sum(0)
            out[y0 // B:(y0 + rows) // B] = s.reshape(rows // B, B, ox, B).sum((1, 3)) / B ** 3
        omv, p0 = memoryview(out).cast("B"), 0
        while p0 < len(omv):                                     # 64 MB pieces
            p0 += os.pwrite(fo, omv[p0:p0 + (64 << 20)], ooff + k * oy * ox * 4 + p0)
        open(marker, "w").close()
        n += 1
        if rank == 0 and n % 5 == 0:
            print(f"rank 0: {n} slices, {(time.time() - t0) / n:.1f} s each, slice {k}/{oz}", flush=True)
    print(f"rank {rank} done: {n} slices in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["create", "run"])
    p.add_argument("src")
    p.add_argument("out")
    p.add_argument("--bin", type=int, required=True)
    p.add_argument("--band", type=int, default=256)
    p.add_argument("--only", type=int, nargs=2, help="output slices K0 K1 only (tests)")
    a = p.parse_args()
    create(a) if a.mode == "create" else run(a)
