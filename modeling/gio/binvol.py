#!/usr/bin/env python
"""Binned copies of rec12 and of raw scans, written next to them (GPFS, run on
the nodes that mount it).  One node creates the outputs (init), then every node
processes its share (run K N W: node K of N, W worker processes).

  rec12:  OUT_bin2x2.h5, OUT_bin4x4.h5  = mean over 2x2x2 / 4x4x4 voxels (float32)
          one pass: each group of 4 slices -> 2 bin2 slices + 1 bin4 slice
  raw:    NAME_bin2x2.h5, NAME_bin4x4.h5 = detector pixels binned 2x2 / 4x4
          (data, data_white, data_dark; uint16, rounded mean), all angles and
          all metadata groups kept

  python binvol.py init-rec REC.h5          python binvol.py run-rec  REC.h5 K N W
  python binvol.py init-raw RAW.h5...       python binvol.py run-raw  K N W RAW.h5...
"""
import mmap
import os
import sys
import time
from multiprocessing import Pool

import h5py
import numpy as np

BINS = (2, 4)


def outname(path, b):
    root, ext = os.path.splitext(path)
    return f"{root}_bin{b}x{b}{ext}"


def create(path, shape, dtype, chunks, attrs=None):
    """chunked dataset, chunks allocated at creation, never filled, aligned"""
    f = h5py.File(path, "w", alignment_threshold=1, alignment_interval=4096, libver="latest")
    g = f.require_group("exchange")
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_chunk(tuple(int(c) for c in chunks))
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    dsid = h5py.h5d.create(g.id, b"data", h5py.h5t.py_create(np.dtype(dtype)),
                           h5py.h5s.create_simple(tuple(int(s) for s in shape)), dcpl=dcpl)
    d = h5py.Dataset(dsid)
    for k, v in (attrs or {}).items():
        d.attrs[k] = v
    return f


def offsets(path, n, dset="exchange/data"):
    with h5py.File(path, "r") as f:
        did = f[dset].id
        return np.array([did.get_chunk_info_by_coord((i, 0, 0)).byte_offset for i in range(n)], np.int64)


def bin2d(a, b, out_dtype=np.float32):
    ny, nx = a.shape[0] // b * b, a.shape[1] // b * b
    s = a[:ny, :nx].reshape(ny // b, b, nx, ).astype(np.float32).sum(1)
    s = s.reshape(ny // b, nx // b, b).sum(2) / (b * b)
    return np.rint(s).astype(out_dtype) if np.dtype(out_dtype).kind == "u" else s.astype(out_dtype)


def pread_full(fd, buf, off, n):
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = os.preadv(fd, [mv[got:min(got + (64 << 20), n)]], off + got)
        if r <= 0:
            raise IOError(f"short read at {off + got}")
        got += r


def pwrite_full(fd, arr, off):
    mv = memoryview(np.ascontiguousarray(arr)).cast("B")
    put = 0
    while put < len(mv):
        put += os.pwrite(fd, mv[put:], off + put)


# ------------------------------------------------------------------ rec12
def init_rec(rec):
    with h5py.File(rec, "r") as f:
        d = f["exchange/data"]
        nz, ny, nx = d.shape
        attrs = dict(d.attrs)
    for b in BINS:
        a = {k: v for k, v in attrs.items()}
        a.update(binning=b, source=rec, description=f"rec12 binned {b}x{b}x{b} (mean)")
        f = create(outname(rec, b), (nz // b, ny // b, nx // b), "<f4", (1, ny // b, nx // b), a)
        f.close()
        print("created", outname(rec, b), (nz // b, ny // b, nx // b), flush=True)


G = {}


def rec_init_worker(rec):
    with h5py.File(rec, "r") as f:
        G["shape"] = f["exchange/data"].shape
    nz, ny, nx = G["shape"]
    G["off"] = offsets(rec, nz)
    G["off2"] = offsets(outname(rec, 2), nz // 2)
    G["off4"] = offsets(outname(rec, 4), nz // 4)
    G["fi"] = os.open(rec, os.O_RDONLY | os.O_DIRECT)
    G["f2"] = os.open(outname(rec, 2), os.O_WRONLY)
    G["f4"] = os.open(outname(rec, 4), os.O_WRONLY)
    G["S"] = ny * nx * 4
    G["mm"] = mmap.mmap(-1, G["S"] + 8192)
    G["buf"] = np.frombuffer(G["mm"], np.float32, ny * nx).reshape(ny, nx)


def rec_group(k):
    """slices 4k..4k+3 -> bin2 slices 2k, 2k+1 and bin4 slice k"""
    nz, ny, nx = G["shape"]
    S = G["S"]
    halves = []
    for p in range(2):
        z0 = 4 * k + 2 * p
        if z0 + 1 >= nz or z0 // 2 >= nz // 2:
            break
        acc = None
        for z in (z0, z0 + 1):
            pread_full(G["fi"], G["mm"], int(G["off"][z]), S + (-S) % 4096)
            s = bin2d(G["buf"], 2)
            acc = s if acc is None else acc + s
        acc *= 0.5
        pwrite_full(G["f2"], acc, int(G["off2"][z0 // 2]))
        halves.append(acc)
    if len(halves) == 2 and k < nz // 4:
        pwrite_full(G["f4"], bin2d(0.5 * (halves[0] + halves[1]), 2), int(G["off4"][k]))
    return k


def run_rec(rec, K, N, W):
    with h5py.File(rec, "r") as f:
        nz = f["exchange/data"].shape[0]
    groups = list(range(K, (nz + 3) // 4, N))
    t0 = time.time()
    with Pool(W, rec_init_worker, (rec,)) as pool:
        for i, _ in enumerate(pool.imap_unordered(rec_group, groups, chunksize=2), 1):
            if i % 200 == 0 or i == len(groups):
                dt = time.time() - t0
                print(f"node {K}: {i}/{len(groups)} groups, {i * 4 * 1.761 / dt:.2f} GB/s read, "
                      f"eta {(len(groups) - i) * dt / i / 60:.0f} min", flush=True)
    print(f"node {K}: rec done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ raw
def init_raw(raws):
    for raw in raws:
        with h5py.File(raw, "r") as src:
            d = src["exchange/data"]
            nt, ny, nx = d.shape
            for b in BINS:
                out = outname(raw, b)
                f = create(out, (nt, ny // b, nx // b), d.dtype, (1, ny // b, nx // b),
                           dict(d.attrs) | {"binning": b})
                for k in src:                              # metadata groups as they are
                    if k != "exchange":
                        src.copy(src[k], f, name=k)
                for k in src["exchange"]:
                    if k == "data":
                        continue
                    s = src["exchange"][k]
                    if k in ("data_white", "data_dark"):  # small: binned here
                        f["exchange"].create_dataset(k, data=np.stack([bin2d(x, b, s.dtype) for x in s[:]]))
                        for a, v in s.attrs.items():
                            f["exchange"][k].attrs[a] = v
                    else:
                        src.copy(s, f["exchange"], name=k)
                f.close()
        print("created", os.path.basename(outname(raw, 2)), os.path.basename(outname(raw, 4)), flush=True)


def raw_init_worker():
    G["files"] = {}


def raw_files(raw):
    if raw not in G["files"]:
        with h5py.File(raw, "r") as f:
            nt, ny, nx = f["exchange/data"].shape
        G["files"][raw] = dict(
            nt=nt, ny=ny, nx=nx, off=offsets(raw, nt),
            off2=offsets(outname(raw, 2), nt), off4=offsets(outname(raw, 4), nt),
            fi=os.open(raw, os.O_RDONLY), f2=os.open(outname(raw, 2), os.O_WRONLY),
            f4=os.open(outname(raw, 4), os.O_WRONLY), f4r=os.open(outname(raw, 4), os.O_RDONLY),
            buf=bytearray(ny * nx * 2))
    return G["files"][raw]


def raw_block(job):
    raw, t0, t1 = job
    r = raw_files(raw)
    n = r["ny"] * r["nx"] * 2
    if os.environ.get("BINVOL_SKIP_DONE"):   # resume: block done if its last bin4 frame is written
        n4 = (r["ny"] // 4) * (r["nx"] // 4) * 2
        if np.any(np.frombuffer(os.pread(r["f4r"], n4, int(r["off4"][t1 - 1])), np.uint16)):
            return 0
    for t in range(t0, t1):
        pread_full(r["fi"], r["buf"], int(r["off"][t]), n)
        a = np.frombuffer(r["buf"], np.uint16).reshape(r["ny"], r["nx"])
        pwrite_full(r["f2"], bin2d(a, 2, np.uint16), int(r["off2"][t]))
        pwrite_full(r["f4"], bin2d(a, 4, np.uint16), int(r["off4"][t]))
    return (t1 - t0) * n


def run_raw(K, N, W, raws):
    jobs = []
    for raw in raws:
        with h5py.File(raw, "r") as f:
            nt = f["exchange/data"].shape[0]
        jobs += [(raw, t, min(t + 64, nt)) for t in range(0, nt, 64)]
    jobs = jobs[K::N]
    t0, done = time.time(), 0
    with Pool(W, raw_init_worker) as pool:
        for i, nb in enumerate(pool.imap_unordered(raw_block, jobs), 1):
            done += nb
            if i % 300 == 0 or i == len(jobs):
                dt = time.time() - t0
                print(f"node {K}: {i}/{len(jobs)} blocks, {done / dt / 1e9:.2f} GB/s read, "
                      f"eta {(len(jobs) - i) * dt / i / 60:.0f} min", flush=True)
    print(f"node {K}: raw done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "init-rec":
        init_rec(sys.argv[2])
    elif cmd == "run-rec":
        run_rec(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "init-raw":
        init_raw(sys.argv[2:])
    elif cmd == "run-raw":
        run_raw(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
