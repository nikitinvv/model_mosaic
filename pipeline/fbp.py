#!/usr/bin/env python
"""FBP of paganin_sino.h5 -> rec.h5 (N, N per slice), slices round-robin over ranks.

    mpiexec ... python fbp.py --data-dir OUT [--filter shepp] [--col-hp 1001] \
        [--ortho-y Y] [--ortho-x X] [--fill]
    cuts only (no rec.h5): ... --cuts-only DIR --ortho-y Y --ortho-x X [--z-step K]
"""
import argparse
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
from mpi4py import MPI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
COMM = MPI.COMM_WORLD
RANK, SIZE = COMM.rank, COMM.size


def open_h5_retry(path, tries=30, wait=2.0):
    """h5py.File(path, 'r'), retried: Lustre can briefly report a file's old size."""
    for i in range(tries):
        try:
            return h5py.File(path, "r")
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


def chunk_offsets(path):
    """{t0 of chunk, z: byte offset} of exchange/data, chunks (CT, 1, N)"""
    with open_h5_retry(path) as f:
        d = f["exchange/data"]
        if d.chunks is None or d.chunks[1:] != (1, d.shape[2]) or d.compression:
            raise SystemExit(f"{path}: chunks {d.chunks}, expected (CT, 1, {d.shape[2]})")
        off = {}

        def cb(ci):
            off[(int(ci.chunk_offset[0]), int(ci.chunk_offset[1]))] = int(ci.byte_offset)
        d.id.chunk_iter(cb)
        return d.chunks[0], off


def log(*a):
    if RANK == 0:
        print(*a, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True, help="folder with the input and the output")
    p.add_argument("--src", default="paganin_sino.h5")
    p.add_argument("--out", default="rec.h5")
    p.add_argument("--filter", default="shepp")
    p.add_argument("--col-hp", type=int, default=1001,
                   help="ring removal: subtract the angle-mean minus its running median "
                        "of this width along the columns; 0 = off")
    p.add_argument("--ortho-y", type=int, nargs="*", default=[], help="save row y of every slice")
    p.add_argument("--ortho-x", type=int, nargs="*", default=[], help="save column x of every slice")
    p.add_argument("--fill", action="store_true", help="keep rec.h5; redo only empty slices")
    p.add_argument("--slices", type=int, nargs=2, default=None, metavar=("Z0", "Z1"),
                   help="only slices Z0 .. Z1-1 (rec.h5 keeps its full shape; the others stay empty)")
    p.add_argument("--cuts-only", default=None, metavar="DIR", help="only the ortho cuts, into DIR")
    p.add_argument("--z-step", type=int, default=1, help="--cuts-only: every k-th slice")
    a = p.parse_args()

    src_fn, out_fn = f"{a.data_dir}/{a.src}", f"{a.data_dir}/{a.out}"
    if a.cuts_only is not None and not (a.ortho_y or a.ortho_x):
        raise SystemExit("--cuts-only needs --ortho-y and/or --ortho-x")

    # metadata: rank 0 reads, broadcasts
    meta = None
    if RANK == 0:
        with open_h5_retry(src_fn) as f:
            d = f["exchange/data"]
            meta = (d.shape, f["exchange/theta"][:].astype(np.float64), dict(d.attrs))
        meta += chunk_offsets(src_fn)
    (NT, NZ, Ns), theta_deg, at, CT, src_off = COMM.bcast(meta, root=0)
    N = int(at.get("width", Ns))       # rows are stored Ns wide (page alignment), N used
    NOUT = int(at.get("real_rows", NZ))
    center = float(at.get("axis_column", N / 2))
    slices = list(range(*a.slices)) if a.slices else list(range(NOUT))
    done = out_fn + ".done"            # one marker per completely written slice
    PIECE = 64 << 20                   # write piece (bytes)
    log(f"src ({NT}, {NZ}, {N}) theta {theta_deg[0]:.3f}..{theta_deg[-1]:.3f}; centre {center}; "
        f"{NOUT} slices, {SIZE} ranks; filter {a.filter}; out ({NOUT}, {N}, {N}) = "
        f"{NOUT * N * N * 4 / 1e12:.2f} TB -> {out_fn}")

    # output: rank 0 creates it (all chunks allocated, 4 KiB aligned) and broadcasts offsets
    big = N * N * 4 >= 2**32          # slice over HDF5's 4 GiB chunk limit: contiguous
    off = ino = None
    cuts = a.cuts_only is not None
    if cuts:
        slices = list(range(0, NOUT, a.z_step))
    if RANK == 0 and not cuts:
        if not a.fill:
            if os.path.exists(out_fn):
                os.remove(out_fn)
            import gio_h5
            gio_h5.wide_stripe(out_fn)        # one big file: all storage servers
            with h5py.File(out_fn, "w", alignment_threshold=1, alignment_interval=4096) as f:
                g = f.create_group("exchange")
                dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                if big:
                    dcpl.set_layout(h5py.h5d.CONTIGUOUS)
                else:
                    dcpl.set_chunk((1, N, N))
                dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
                dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
                dset = h5py.Dataset(h5py.h5d.create(g.id, b"data", h5py.h5t.IEEE_F32LE,
                                                    h5py.h5s.create_simple((NOUT, N, N)), dcpl=dcpl))
                for k, v in dict(source=src_fn, center=center, fbp_filter=a.filter,
                                 method="FBP1DReal (folded 180 deg)",
                                 axes="z:y:x", description="ReconData").items():
                    dset.attrs[k] = v
                g.create_dataset("theta", data=theta_deg.astype(np.float32))
        with h5py.File(out_fn, "r") as f:
            dsid = f["exchange/data"].id
            off = np.zeros(NOUT, np.int64)
            if big:
                off[:] = dsid.get_offset() + np.arange(NOUT, dtype=np.int64) * (N * N * 4)
            else:
                for i in range(dsid.get_num_chunks()):
                    ci = dsid.get_chunk_info(i)
                    off[ci.chunk_offset[0]] = ci.byte_offset
        ino = os.stat(out_fn).st_ino
    off, ino = COMM.bcast((off, ino), root=0)
    if cuts:
        pass
    elif a.fill:                         # redo the slices without a marker
        todo = None
        if RANK == 0 and os.path.isdir(done):
            have = {int(x) for x in os.listdir(done)}
            todo = [z for z in slices if z not in have]
        todo = COMM.bcast(todo, root=0)
        if todo is None:               # rec.h5 from before the markers: sample every write piece
            fdc, bad, ok = os.open(out_fn, os.O_RDONLY), [], []
            for z in slices[RANK::SIZE]:
                full = True
                for p0 in range(0, N * N * 4, PIECE):
                    r = min((p0 + min(PIECE, N * N * 4 - p0) // 2) // (N * 4), N - 1)
                    v = np.frombuffer(os.pread(fdc, 64, int(off[z]) + (r * N + N // 2 - 8) * 4), np.float32)
                    if not v.any():
                        full = False
                        break
                (ok if full else bad).append(z)
            os.close(fdc)
            ok, bad = COMM.allgather(ok), COMM.allgather(bad)
            todo = sorted(z for b in bad for z in b)
            if RANK == 0:
                os.makedirs(done, exist_ok=True)
                for z in (z for o in ok for z in o):
                    open(f"{done}/{z}", "w").close()
        log(f"fill: {len(todo)} of {NOUT} slices to (re)do")
        slices = todo
    elif RANK == 0:
        shutil.rmtree(done, ignore_errors=True)
        os.makedirs(done)
    COMM.Barrier()
    mine = slices[RANK::SIZE]
    fo = fod = None
    for i in range(0 if cuts else 60):                # the new file may not be visible on this node yet
        try:
            fo = os.open(out_fn, os.O_WRONLY)
            if os.fstat(fo).st_ino == ino:
                break
            os.close(fo)               # still the old, deleted rec.h5
        except FileNotFoundError:
            pass
        if i == 59:
            raise SystemExit(f"rank {RANK}: cannot open the new {out_fn}")
        time.sleep(2)
    try:                               # O_DIRECT for 4 KiB-aligned pieces (keeps the page cache free)
        fod = None if cuts else os.open(out_fn, os.O_WRONLY | os.O_DIRECT)
    except (OSError, AttributeError):
        fod = None

    # ortho cuts: one row / column of every slice, raw float32 (NOUT, N)
    ortho = [("y", v) for v in a.ortho_y] + [("x", v) for v in a.ortho_x]
    for ax, v in ortho:
        if not 0 <= v < N:
            raise SystemExit(f"--ortho-{ax} {v} outside 0..{N - 1}")
    odir = a.cuts_only if cuts else os.path.dirname(out_fn)
    if RANK == 0:
        os.makedirs(odir, exist_ok=True)
        for ax, v in ortho:
            fn = f"{odir}/ortho_{ax}{v}.f32"
            if not a.fill or not os.path.exists(fn):
                open(fn, "wb").close()
            os.truncate(fn, NOUT * N * 4)
    COMM.Barrier()
    ofd = {(ax, v): os.open(f"{odir}/ortho_{ax}{v}.f32", os.O_WRONLY) for ax, v in ortho}

    import cupy as cp
    from fbp1d_real import FBP1DReal
    fbp = FBP1DReal(N, NT, (theta_deg / 180 * np.pi).astype(np.float32), center, a.filter)
    buf = np.frombuffer(cp.cuda.alloc_pinned_memory(N * N * 4), np.float32, N * N).reshape(1, N, N)

    PAGE = 4096
    fd_in = os.open(src_fn, os.O_RDONLY)
    try:                               # O_DIRECT reads of page-aligned chunks
        fdd_in = os.open(src_fn, os.O_RDONLY | os.O_DIRECT)
    except (OSError, AttributeError):
        fdd_in = None
    rpool = ThreadPoolExecutor(16)
    wpool = ThreadPoolExecutor(8)
    reader = ThreadPoolExecutor(1)
    writer = ThreadPoolExecutor(1)
    row_b = Ns * 4

    def read(z):
        t = time.time()
        raw = np.empty(NT * row_b + 2 * PAGE, np.uint8)        # page-aligned, + slack for
        a0 = -raw.ctypes.data % PAGE                            # the last chunk's round-up
        raw = raw[a0:a0 + NT * row_b + PAGE]
        x = raw[:NT * row_b].view(np.float32).reshape(NT, 1, Ns)[:, :, :N]
        mva = memoryview(raw)

        def one(t0):                   # one whole chunk = angles t0.. of row z
            n = (min(t0 + CT, NT) - t0) * row_b
            p0, base, got = t0 * row_b, src_off[(t0, z)], 0
            if (fdd_in is not None and p0 % PAGE == 0 and base % PAGE == 0
                    and (n % PAGE == 0 or t0 + CT >= NT)):
                try:
                    r = os.preadv(fdd_in, [mva[p0:p0 + -(-n // PAGE) * PAGE]], base)
                    got = n if r >= n else max(r - r % PAGE, 0)
                except OSError:        # e.g. GPFS refuses very large O_DIRECT reads: read buffered
                    got = 0
            while got < n:             # buffered: unaligned chunks or a short read
                r = os.preadv(fd_in, [mva[p0 + got:p0 + n]], base + got)
                if r <= 0:
                    raise IOError(f"short read at {base + got}")
                got += r
        list(rpool.map(one, range(0, NT, CT)))
        if a.col_hp:                   # column-fixed leftovers (rings)
            from scipy import ndimage
            m = x.mean(0)
            x -= (m - ndimage.median_filter(m, (1, a.col_hp), mode="nearest"))[None]
        return z, x, time.time() - t

    def write(z):
        t = time.time()
        piece = PIECE
        mv = memoryview(buf[0]).cast("B")

        def put(p0):
            part, o, pos = mv[p0:p0 + piece], int(off[z]) + p0, 0
            if fod is not None and not (o % 4096 or len(part) % 4096
                                        or np.frombuffer(part, np.uint8).ctypes.data % 4096):
                while pos < len(part):
                    pos += os.pwrite(fod, part[pos:], o + pos)
                    if pos % 4096:     # partial, unaligned: finish buffered
                        break
            while pos < len(part):
                pos += os.pwrite(fo, part[pos:], o + pos)
        if not cuts:
            list(wpool.map(put, range(0, len(mv), piece)))
        for (ax, v), fd in ofd.items():
            line = buf[0, v] if ax == "y" else np.ascontiguousarray(buf[0, :, v])
            os.pwrite(fd, line.tobytes(), z * N * 4)
        if not cuts:
            os.fsync(fo)
            open(f"{done}/{z}", "w").close()   # slice complete
        return time.time() - t

    t0 = time.time()
    tr = tc = tw = 0.0
    pend = None
    nxt = reader.submit(read, mine[0]) if mine else None
    for i in range(len(mine)):
        z, x, dt = nxt.result()
        nxt = None
        tr += dt
        if pend is not None:           # buf is free again
            tw += pend.result()
        t = time.time()

        def read_next(i=i):            # after the filter: one input slice in memory
            nonlocal nxt
            if i + 1 < len(mine):
                nxt = reader.submit(read, mine[i + 1])
        arg = [x]
        del x
        fbp.backproject(arg, np.zeros(1, np.float32), buf, after_filter=read_next)
        tc += time.time() - t
        pend = writer.submit(write, z)
        print(f"  [rank {RANK}] slice {i + 1}/{len(mine)} z={z} read={tr:.0f}s fbp={tc:.0f}s "
              f"write={tw:.0f}s elapsed={time.time() - t0:.0f}s", flush=True)
    if pend is not None:
        tw += pend.result()
    if fo is not None:
        os.fsync(fo)
        os.close(fo)
    if fod is not None:
        os.close(fod)
    for fd in ofd.values():
        os.fsync(fd)
        os.close(fd)
    os.close(fd_in)
    if fdd_in is not None:
        os.close(fdd_in)
    for ex in (reader, writer, rpool, wpool):
        ex.shutdown()
    print(f"  [rank {RANK}] done: read={tr:.0f}s fbp={tc:.0f}s write={tw:.0f}s "
          f"total={time.time() - t0:.0f}s", flush=True)
    COMM.Barrier()
    log(f"wrote {len(slices)} slices to {odir + ' (cuts only)' if cuts else out_fn} "
        f"in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    from mpi_utils import run_main
    run_main(main)
