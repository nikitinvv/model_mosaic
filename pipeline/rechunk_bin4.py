"""Rechunk the brain-only bin4 volume (bin4_brain.h5, axes z:y:x) for fast planes along y and x.
  bin4_brain_yzx.h5   axes y:z:x   a y-plane (rows z, cols x) is one contiguous block
  bin4_brain_xzy.h5   axes x:z:y   an x-plane (rows z, cols y) is one contiguous block
Both are plain contiguous float32 datasets 'exchange/data', created sparse (holes read as 0).  The source is read once, in slabs of --bz z-slices
restricted to the bounding box of the brain (from the bin32 mask); each slab is written to both files.  Restartable (done/ markers).
  python rechunk_bin4.py create SRC MASK32.npy OUTDIR [--bz 8]
  mpiexec ... python rechunk_bin4.py run SRC OUTDIR [--only A B]        rank = PMI_RANK
  python rechunk_bin4.py verify SRC OUTDIR [--only A B]
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bin_rec import info

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["create", "run", "verify"])
p.add_argument("src")
p.add_argument("a2")                         # create: mask32.npy;  run / verify: OUTDIR
p.add_argument("a3", nargs="?")              # create: OUTDIR
p.add_argument("--bz", type=int, default=8)
p.add_argument("--only", type=int, nargs=2, help="slab numbers A..B-1 only (tests)")
a = p.parse_args()
OUT = a.a3 if a.mode == "create" else a.a2
YF, XF = f"{OUT}/bin4_brain_yzx.h5", f"{OUT}/bin4_brain_xzy.h5"


def pwrite_all(fd, buf, off):
    mv = memoryview(buf).cast("B")
    done = 0
    while done < len(mv):
        done += os.pwrite(fd, mv[done:], off + done)


def create():
    (NZ, NY, NX), _ = info(a.src)
    with h5py.File(a.src, "r") as f:
        cs = [int(v) for v in f["exchange/data"].attrs["crop_zyx_start_bin4"]]
    os.makedirs(OUT + "/done", exist_ok=True)
    if not os.path.exists(OUT + "/slabs.npy"):
        m = np.load(a.a2, mmap_mode="r")                     # bin32 mask of the whole volume; bin4_brain voxel (z, y, x) = bin32 voxel (z/8, (y+cs_y)/8, (x+cs_x)/8)
        t0 = time.time()
        box = np.zeros((m.shape[0], 4), np.int64)
        for k in range(m.shape[0]):
            pl = np.asarray(m[k]) > 0
            ys, xs = np.flatnonzero(pl.any(1)), np.flatnonzero(pl.any(0))
            if len(ys):
                box[k] = (ys[0], ys[-1] + 1, xs[0], xs[-1] + 1)
        ns = -(-NZ // a.bz)
        slabs = np.zeros((ns, 4), np.int64)
        for i in range(ns):
            z0, z1 = i * a.bz, min((i + 1) * a.bz, NZ)
            rows = box[z0 // 8:(z1 - 1) // 8 + 1]
            rows = rows[rows[:, 1] > rows[:, 0]]
            if len(rows):
                ya, yb = rows[:, 0].min() * 8 - cs[1] - 8, rows[:, 1].max() * 8 - cs[1] + 8
                xa, xb = rows[:, 2].min() * 8 - cs[2] - 8, rows[:, 3].max() * 8 - cs[2] + 8
                slabs[i] = (max(ya, 0), min(yb, NY), max(xa, 0), min(xb, NX))
        np.save(OUT + "/slabs.npy", slabs)
        nz = int((slabs[:, 1] > slabs[:, 0]).sum())
        vox = float(((slabs[:, 1] - slabs[:, 0]) * (slabs[:, 3] - slabs[:, 2])).sum()) * a.bz
        print(f"slabs {ns}, with brain {nz}; voxels to move {vox / 1e12:.2f} T = {vox * 4 / 1e12:.2f} TB per file  [{time.time() - t0:.0f}s]", flush=True)
    import gio_h5
    for fn, shape, axes in ((YF, (NY, NZ, NX), "y:z:x"), (XF, (NX, NZ, NY), "x:z:y")):
        if os.path.exists(fn):
            assert info(fn)[0] == shape, fn
            continue
        gio_h5.wide_stripe(fn)
        with h5py.File(fn, "w", alignment_threshold=1, alignment_interval=4096) as f:
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_layout(h5py.h5d.CONTIGUOUS)
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            g = f.create_group("exchange")
            ds = h5py.Dataset(h5py.h5d.create(g.id, b"data", h5py.h5t.IEEE_F32LE, h5py.h5s.create_simple(shape), dcpl=dcpl))
            ds.attrs["axes"] = axes
            ds.attrs["source"] = a.src
            ds.attrs["source_axes"] = "z:y:x"
            ds.attrs["crop_zyx_start_bin4"] = np.array(cs, np.int64)
        print(f"created {fn} {shape} {axes}", flush=True)


def run():
    rank, size = int(os.environ.get("PMI_RANK", 0)), int(os.environ.get("PMI_SIZE", 1))
    (NZ, NY, NX), offs = info(a.src)
    offy, offx = info(YF)[1], info(XF)[1]
    slabs = np.load(OUT + "/slabs.npy"); B = a.bz
    fd, fy, fx = os.open(a.src, os.O_RDONLY), os.open(YF, os.O_WRONLY), os.open(XF, os.O_WRONLY)
    tasks = [i for i in range(len(slabs)) if slabs[i, 1] > slabs[i, 0]]
    if a.only:
        tasks = [i for i in tasks if a.only[0] <= i < a.only[1]]
    pool = ThreadPoolExecutor(16)
    t00, n = time.time(), 0
    for j, i in enumerate(tasks):
        if j % size != rank or os.path.exists(f"{OUT}/done/{i}"):
            continue
        t0 = time.time()
        z0, z1 = i * B, min((i + 1) * B, NZ); bz = z1 - z0
        ya, yb, xa, xb = (int(v) for v in slabs[i]); ny, nx = yb - ya, xb - xa
        slab = np.empty((bz, ny, NX), np.float32)
        for k in range(bz):                                  # rows ya..yb of slice z0+k are contiguous in the source
            mv = memoryview(slab[k]).cast("B"); pos = offs + (((z0 + k) * NY + ya) * NX) * 4; got = 0
            while got < len(mv):
                r = os.preadv(fd, [mv[got:got + (256 << 20)]], pos + got)
                if r <= 0:
                    raise IOError(f"short read, slice {z0 + k}")
                got += r
        t1 = time.time()

        def wy(rng):
            for y in range(*rng):
                for k in range(bz):
                    pwrite_all(fy, slab[k, y, xa:xb], offy + (((ya + y) * NZ + z0 + k) * NX + xa) * 4)
        list(pool.map(wy, [(s, min(s + 128, ny)) for s in range(0, ny, 128)]))
        t2 = time.time()
        xt = np.ascontiguousarray(slab[:, :, xa:xb].transpose(2, 0, 1)); del slab        # (x, z, y)

        def wx(rng):
            for x in range(*rng):
                for k in range(bz):
                    pwrite_all(fx, xt[x, k], offx + (((xa + x) * NZ + z0 + k) * NY + ya) * 4)
        list(pool.map(wx, [(s, min(s + 128, nx)) for s in range(0, nx, 128)]))
        open(f"{OUT}/done/{i}", "w").close(); n += 1
        if rank == 0 and n % 5 == 1:
            print(f"rank 0: slab {i} ({ny} x {nx}): read {t1 - t0:.1f}s, write y-file {t2 - t1:.1f}s, transpose+write x-file {time.time() - t2:.1f}s; {n} done in {(time.time() - t00) / 60:.1f} min", flush=True)
    print(f"rank {rank} done: {n} slabs in {(time.time() - t00) / 60:.1f} min", flush=True)


def verify():
    (NZ, NY, NX), _ = info(a.src)
    slabs = np.load(OUT + "/slabs.npy"); B = a.bz
    ids = [i for i in range(len(slabs)) if slabs[i, 1] > slabs[i, 0] and os.path.exists(f"{OUT}/done/{i}")]
    if a.only:
        ids = [i for i in ids if a.only[0] <= i < a.only[1]]
    print(f"{len(ids)} finished slabs to check")
    rng = np.random.default_rng(0)
    bad = 0
    with h5py.File(a.src, "r") as fs, h5py.File(YF, "r") as fy, h5py.File(XF, "r") as fx:
        S, Y, X = fs["exchange/data"], fy["exchange/data"], fx["exchange/data"]
        for i in rng.choice(ids, min(4, len(ids)), replace=False):
            z0, z1 = i * B, min((i + 1) * B, NZ); ya, yb, xa, xb = (int(v) for v in slabs[i])
            for _ in range(3):
                y, x = int(rng.integers(ya, yb)), int(rng.integers(xa, xb))
                ref_y = S[z0:z1, y, :]; got_y = Y[y, z0:z1, :]
                ref_x = S[z0:z1, :, x]; got_x = X[x, z0:z1, :]
                dy, dx = float(np.abs(ref_y - got_y).max()), float(np.abs(ref_x - got_x).max())
                bad += (dy != 0) + (dx != 0)
                print(f"slab {i} z {z0}-{z1}: y-plane {y}: max diff {dy:.1e} (nonzero {int((ref_y != 0).sum())}); x-plane {x}: max diff {dx:.1e} (nonzero {int((ref_x != 0).sum())})")
    print("VERIFY", "FAILED" if bad else "OK")


{"create": create, "run": run, "verify": verify}[a.mode]()
