#!/usr/bin/env python
"""FBP of the folded 180 deg data with tomocupy's own Fourier-based method.

Input:  {path}/model_big1x/paganin.h5   (NT, NZ, N) float32, -log(Paganin),
        theta 0..180 deg; the fold puts the rotation axis at column N/2.
Output: {path}/model_big1x/rec.h5       (NOUT, N, N) float32, one chunk per
        slice; slice k = stitched row R0 + k.  By default the stitcher's
        padding rows are left out (real_rows from stitched.h5).

The backprojection is exactly tomocupy's (recon_steps, fourierrec):
  fbp_filter_center  edge-padded to ne = 4N, filter x exp(-2 pi i
                     (-center + N/2) t) on the GPU (cfunc_filter)
  FourierRec         slice pairs packed as re + i*im, USFFT with the whole
                     (2N+2m)^2 grid on the GPU, binned scatter (cfunc_fourierrec)
so the values are in tomocupy's units.

Per rank (one GPU): slabs of --nzslab slices, round-robin over ranks.  The
next slab is read in a background thread and the previous one written in
another while the GPU works.  Writes are pwrites into the slice's
pre-allocated chunk (no MPI-IO); MPI is used only for the create barrier.

    mpirun -n R set_affinity_gpu.sh python step8_fbp_fold.py --path OUT \\
        --filter shepp

Run in the tomocupy-mpi env.
"""
import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import h5py
import cupy as cp
from mpi4py import MPI

from tomocupy.reconstruction.fourierrec import FourierRec
from tomocupy.reconstruction.fbp_filter import FBPFilter

import sys
# under gio/run.py (I/O forwarding to /gdata): compute-only communicator, and
# every file access goes through the I/O servers
_gio = sys.modules.get("gio")
REMOTE = bool(_gio is not None and _gio.active())
COMM = _gio.COMM if REMOTE else MPI.COMM_WORLD
RANK, SIZE = COMM.rank, COMM.size


class RemoteRowReader:
    """DirectRowReader through gio: same block reads, offsets and bytes from
    the I/O servers (chunk offsets listed once on rank 0, broadcast)."""

    def __init__(self, path, shape, chunks, offsets, nthreads=32):
        (self.nt, self.nz, self.n), (self.ct, self.cz, _) = shape, chunks
        self.off = offsets
        self.f = _gio.RemoteFile(path)
        self.pool = ThreadPoolExecutor(nthreads)

    def read(self, z0, z1, out):
        """out[:, :z1-z0] = data[:, z0:z1]"""
        n, cz = self.n, self.cz
        jobs = [(tc, zc) for tc in range(0, self.nt, self.ct)
                for zc in range(z0 - z0 % cz, z1, cz)]

        def one(job):
            tc, zc = job
            base = self.off[(tc, zc, 0)]
            a, b = max(z0, zc), min(z1, zc + cz)
            for k in range(tc, min(tc + self.ct, self.nt)):
                self.f.pread_into(base + ((k - tc) * cz + (a - zc)) * n * 4,
                                  out[k, a - z0:b - z0])

        list(self.pool.map(one, jobs))


class DirectRowReader:
    """Read (NT, rows, N) sinogram blocks of a plain, uncompressed h5 whose
    chunks span whole rows, with preadv in threads.  h5py reads the chunks
    one by one; here only the needed bytes are read, many at a time.
    try_open() returns None for any other layout."""

    @classmethod
    def try_open(cls, path, nthreads=16):
        with h5py.File(path, "r") as f:
            d = f["exchange/data"]
            if (d.is_virtual or d.chunks is None or d.compression
                    or d.dtype != np.float32 or d.chunks[2] != d.shape[2]):
                return None
            shape, chunks = d.shape, d.chunks
        return cls(path, shape, chunks, nthreads)

    def __init__(self, path, shape, chunks, nthreads):
        (self.nt, self.nz, self.n), (self.ct, self.cz, _) = shape, chunks
        # chunk byte offsets, looked up when first needed: listing all of
        # them by index is quadratic in the chunk count (~750k here)
        self.h5 = h5py.File(path, "r")
        self.dsid = self.h5["exchange/data"].id
        self.off = {}
        self.fd = os.open(path, os.O_RDONLY)
        self.pool = ThreadPoolExecutor(nthreads)

    def offset(self, tc, zc):
        key = (tc, zc)
        if key not in self.off:
            ci = self.dsid.get_chunk_info_by_coord((tc, zc, 0))
            if ci.filter_mask or ci.byte_offset is None:
                raise IOError(f"chunk {key}: filtered or not allocated")
            self.off[key] = ci.byte_offset
        return self.off[key]

    def read(self, z0, z1, out):
        """out[:, :z1-z0] = data[:, z0:z1]"""
        n, cz = self.n, self.cz
        jobs = [(tc, zc, self.offset(tc, zc)) for tc in range(0, self.nt, self.ct)
                for zc in range(z0 - z0 % cz, z1, cz)]

        def one(job):
            tc, zc, base = job
            a, b = max(z0, zc), min(z1, zc + cz)
            for k in range(tc, min(tc + self.ct, self.nt)):
                mv = memoryview(out[k, a - z0:b - z0]).cast("B")
                pos = base + ((k - tc) * cz + (a - zc)) * n * 4
                got = os.preadv(self.fd, [mv], pos)
                if got != len(mv):
                    raise IOError(f"short read {got} of {len(mv)} at {pos}")

        list(self.pool.map(one, jobs))


def log(*a):
    if RANK == 0:
        print(*a, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--path", required=True)
    p.add_argument("--filter", default="shepp")
    p.add_argument("--center", type=float, default=None,
                   help="tomocupy centre in paganin.h5's frame (default: "
                        "stitched.h5's axis_column, N/2 when folded)")
    p.add_argument("--rows", type=int, nargs=2, default=None,
                   help="rows [R0, R1) of paganin.h5 (default: the real rows)")
    p.add_argument("--crop", type=int, default=0,
                   help="drop this many columns at both sides of the "
                        "sinograms (the far detector edge after the fold)")
    p.add_argument("--out", default="rec.h5", help="output name in model_big1x/")
    p.add_argument("--data-dir", default=None,
                   help="folder with paganin.h5 / stitched.h5 / the output "
                        "(default: PATH/model_big1x)")
    p.add_argument("--col-hp", type=int, default=0,
                   help="ring removal on the sinograms: per row, subtract the "
                        "angle-mean minus its running median of this width "
                        "along the columns; 0 = off")
    p.add_argument("--nzslab", type=int, default=4,
                   help="slices per FourierRec call (even); GPU grid is "
                        "nzslab/2 x (2N)^2 complex64")
    p.add_argument("--fbp1d", action="store_true",
                   help="always use tomocupy1d's FBP1D (FourierRec's grid does "
                        "not fit a 40 GB GPU from N ~ 16000 on)")
    p.add_argument("--block-rows", type=int, default=0,
                   help="cap on rows read per block (RAM per rank is about "
                        "2 x NT x rows x width x 4 bytes); 0 = one file chunk")
    p.add_argument("--fill", action="store_true",
                   help="keep the existing output; compute only blocks that are still empty")
    a = p.parse_args()
    if a.nzslab % 2:
        raise SystemExit("--nzslab must be even")

    d = a.data_dir or f"{a.path}/model_big1x"
    src_fn, out_fn = f"{d}/paganin.h5", f"{d}/{a.out}"
    if REMOTE:                             # headers via the I/O servers
        hdr = st_at = None
        if RANK == 0:
            hdr = _gio.call("meta:h5_header", src_fn)
            if _gio.call("meta:exists", f"{d}/stitched.h5"):
                st_at = _gio.call("meta:h5_header", f"{d}/stitched.h5", extra=())["attrs"]
        hdr, st_at = COMM.bcast((hdr, st_at), root=0)
        NT, NZ, NF = hdr["shape"]
        theta_deg = hdr["extra"]["exchange/theta"].astype(np.float64)
        src_chunks = hdr["chunks"]
    else:
        with h5py.File(src_fn, "r") as f:
            NT, NZ, NF = f["exchange/data"].shape
            theta_deg = f["exchange/theta"][:].astype(np.float64)
            src_chunks = f["exchange/data"].chunks
        st_at = None
        if os.path.exists(f"{d}/stitched.h5"):
            with h5py.File(f"{d}/stitched.h5", "r") as f:
                st_at = dict(f["exchange/data"].attrs)
    C = a.crop
    N = NF - 2 * C                         # reconstructed width after the crop
    real, axis = NZ, NF / 2
    if st_at is not None:
        real = int(st_at.get("real_rows", NZ))
        # folded: N/2; --no-fold: the scan's own axis
        axis = float(st_at.get("axis_column", NF / 2))
    R0, R1 = a.rows if a.rows else (0, real)
    NOUT = R1 - R0
    center = (axis if a.center is None else a.center) - C
    # read in blocks of whole file chunks along z (each holding nzslab-slice
    # slabs), so no byte is read twice; ranks take blocks round-robin
    cz = (src_chunks or (1, a.nzslab, 1))[1]
    bz = -(-max(cz, a.nzslab) // a.nzslab) * a.nzslab
    if a.block_rows:                   # partial chunks: less RAM, same bytes
        bz = min(bz, max(a.nzslab, a.block_rows // a.nzslab * a.nzslab))
    blocks = [(max(b, R0), min(b + bz, R1))
              for b in range(R0 - R0 % bz, R1, bz)]
    slabs = list(range(R0, R1, a.nzslab))
    if a.fill and REMOTE:
        raise SystemExit("--fill is not supported through gio yet")
    if a.fill:                         # blocks whose slices are still zero
        with h5py.File(out_fn, "r") as f:
            d = f["exchange/data"]
            todo = [b for b in blocks[RANK::SIZE]
                    if not np.any(d[(b[0] + b[1]) // 2 - R0, N // 2, ::97])]
        todo = sum(COMM.allgather(todo), [])
        log(f"fill: {len(todo)} of {len(blocks)} blocks still empty")
        blocks = sorted(todo)
    mine = blocks[RANK::SIZE]
    log(f"src ({NT}, {NZ}, {N}) theta {theta_deg[0]:.3f}..{theta_deg[-1]:.3f}; "
        f"centre {center} (axis column N/2 = {N / 2}); rows [{R0},{R1}) = "
        f"{NOUT} slices in blocks of {bz} rows, slabs of {a.nzslab}, {SIZE} ranks; "
        f"filter {a.filter}; out ({NOUT}, {N}, {N}) = "
        f"{NOUT * N * N * 4 / 1e12:.2f} TB -> {out_fn}")

    # ---- output: rank 0 creates it, every chunk allocated, 4 KiB aligned
    attrs = dict(source=src_fn, rows=(R0, R1), start_row=R0, center=center,
                 fbp_filter=a.filter, method="tomocupy fourierrec (folded 180 deg)",
                 axes="z:y:x", description="ReconData")
    big = N * N * 4 >= 2**32          # one slice over HDF5's 4 GiB chunk limit: contiguous
    if REMOTE:
        off = None
        if RANK == 0:
            offs = _gio.call("meta:create_h5", out_fn, (NOUT, N, N), "<f4",
                             None if big else (1, N, N),
                             attrs=attrs,
                             datasets={"exchange/theta": theta_deg.astype(np.float32)})
            off = np.array([offs[(z, 0, 0)] for z in range(NOUT)], np.int64)
        off = COMM.bcast(off, root=0)
        fo = _gio.RemoteFile(out_fn, write=True)
    elif RANK == 0 and not a.fill:
        if os.path.exists(out_fn):
            os.remove(out_fn)
        with h5py.File(out_fn, "w", alignment_threshold=1,
                       alignment_interval=4096) as f:
            g = f.create_group("exchange")
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            if big:
                dcpl.set_layout(h5py.h5d.CONTIGUOUS)
            else:
                dcpl.set_chunk((1, N, N))
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            dsid = h5py.h5d.create(g.id, b"data", h5py.h5t.IEEE_F32LE,
                                   h5py.h5s.create_simple((NOUT, N, N)), dcpl=dcpl)
            dset = h5py.Dataset(dsid)
            for k, v in dict(source=src_fn, rows=(R0, R1), start_row=R0,
                             center=center, fbp_filter=a.filter,
                             method="tomocupy fourierrec (folded 180 deg)",
                             axes="z:y:x", description="ReconData").items():
                dset.attrs[k] = v
            g.create_dataset("theta", data=theta_deg.astype(np.float32))
    COMM.Barrier()
    for _ in range(0 if REMOTE else 60):   # NFS: another node may still see the old entry
        try:
            os.listdir(os.path.dirname(out_fn))
            h5py.File(out_fn, "r").close()
            break
        except OSError:
            time.sleep(2)
    if not REMOTE:
        with h5py.File(out_fn, "r") as f:
            dsid = f["exchange/data"].id
            off = np.zeros(NOUT, np.int64)
            if big:
                off[:] = dsid.get_offset() + np.arange(NOUT, dtype=np.int64) * (N * N * 4)
            else:
                for i in range(dsid.get_num_chunks()):
                    ci = dsid.get_chunk_info(i)
                    off[ci.chunk_offset[0]] = ci.byte_offset
        fo = os.open(out_fn, os.O_WRONLY)

    # ---- tomocupy filter + FourierRec on this rank's GPU
    nzs = a.nzslab
    ne = 4 * N
    theta_gpu = cp.asarray((theta_deg / 180 * np.pi).astype(np.float32))
    # tomocupy's cfunc_fourierrec indexes its (2N)^2 grid with 32-bit ints;
    # past that, tomocupy1d's FBP1D (the same maths in streamed 1D passes)
    use_1d = a.fbp1d or 2 * (2 * N) ** 2 >= 2**31
    log(f"backprojection: {'tomocupy1d FBP1D' if use_1d else 'tomocupy FourierRec'}")
    stream = cp.cuda.get_current_stream()
    if use_1d:
        from tomocupy1d.stream.fbp1d import FBP1D
        fbp1d = FBP1D(N, NT, (theta_deg / 180 * np.pi).astype(np.float32),
                      center, a.filter)
    else:
        rec = FourierRec(N, NT, nzs, theta_gpu, "float32")
        fp = min(NT, 1024)                        # angles per filter call
        flt = FBPFilter(ne, fp, 1, "float32")
        wfilter = flt.calc_filter(a.filter)
        t_ = cp.fft.rfftfreq(ne).astype("float32")
        w = (wfilter * cp.exp(-2 * cp.complex64(cp.pi * 1j) *
                              (-center + N / 2) * t_))[None]
        pad = ne // 2 - N // 2
        tmp = cp.zeros((1, fp, ne), cp.float32)
        sino_g = cp.zeros((nzs, NT, N), cp.float32)
        obj_g = cp.zeros((nzs, N, N), cp.float32)
    outs = [cp.cuda.alloc_pinned_memory(nzs * N * N * 4) for _ in range(2)]
    outs = [np.frombuffer(m, np.float32, nzs * N * N).reshape(nzs, N, N)
            for m in outs]

    if REMOTE:
        if src_chunks is None or src_chunks[2] != NF:
            raise SystemExit(f"gio: paganin.h5 chunks {src_chunks} must span whole rows")
        offs = _gio.call("meta:chunk_offsets", src_fn) if RANK == 0 else None
        offs = COMM.bcast(offs, root=0)
        direct = RemoteRowReader(src_fn, (NT, NZ, NF), src_chunks, offs)
        src = d_in = None
        log("paganin.h5 read: gio (I/O servers)")
    else:
        direct = DirectRowReader.try_open(src_fn)
        log(f"paganin.h5 read: {'direct preadv' if direct else 'h5py'}")
        src = h5py.File(src_fn, "r")
        d_in = src["exchange/data"]
    reader = ThreadPoolExecutor(1)
    writer = ThreadPoolExecutor(1)
    wpool = ThreadPoolExecutor(16 if REMOTE else 8)

    def read(block):
        z0, z1 = block
        t = time.time()
        x = np.empty((NT, z1 - z0, NF), np.float32)
        if direct is not None:
            direct.read(z0, z1, x)
        else:
            d_in.read_direct(x, source_sel=np.s_[:, z0:z1, :])
        if C:
            x = np.ascontiguousarray(x[:, :, C:NF - C])
        if a.col_hp:                      # column-fixed leftovers (rings)
            from scipy import ndimage
            m = x.mean(0)
            x -= (m - ndimage.median_filter(m, (1, a.col_hp), mode="nearest"))[None]
        return z0, z1, x, time.time() - t

    def write(buf, z0, nsl):
        t = time.time()
        piece = 64 << 20
        jobs = []
        for k in range(nsl):
            mv = memoryview(buf[k]).cast("B")
            o = int(off[z0 - R0 + k])
            for p0 in range(0, len(mv), piece):
                jobs.append((o + p0, mv[p0:p0 + piece]))

        def put(job):
            o, mv = job
            if REMOTE:
                fo.pwrite(o, mv)
                return
            pos = 0
            while pos < len(mv):
                pos += os.pwrite(fo, mv[pos:], o + pos)

        list(wpool.map(put, jobs))
        return time.time() - t

    t0 = time.time()
    tr = tc = tw = 0.0
    pend = [None, None]                           # write in flight per buffer
    nxt = reader.submit(read, mine[0]) if mine else None
    i = 0                                         # slab counter
    for ib in range(len(mine)):
        bz0, bz1, block, dt = nxt.result()
        tr += dt
        if ib + 1 < len(mine):
            nxt = reader.submit(read, mine[ib + 1])
        for z0 in range(bz0, bz1, nzs):
            z1 = min(z0 + nzs, bz1)
            nsl = z1 - z0
            t = time.time()
            buf = outs[i % 2]
            if pend[i % 2] is not None:           # this buffer's last write
                tw += pend[i % 2].result()
                pend[i % 2] = None
            if use_1d:
                fbp1d.backproject(block[:, z0 - bz0:z1 - bz0],
                                  np.zeros(nsl, np.float32), buf)
                tc += time.time() - t
                pend[i % 2] = writer.submit(write, buf, z0, nsl)
                i += 1
                continue
            sino_g[:] = 0
            sino_g[:nsl] = cp.asarray(block[:, z0 - bz0:z1 - bz0]).swapaxes(0, 1)
            for k in range(nsl):                  # tomocupy fbp_filter_center
                for p0 in range(0, NT, fp):       # in blocks of angles
                    p1 = min(p0 + fp, NT)
                    dk = sino_g[k:k + 1, p0:p1]
                    tb = tmp[:, :p1 - p0]
                    tb[:, :, pad:pad + N] = dk
                    tb[:, :, :pad] = dk[:, :, :1]
                    tb[:, :, pad + N:] = dk[:, :, -1:]
                    tmp[:, p1 - p0:] = 0
                    flt.filter(tmp, w, stream)
                    dk[:] = tb[:, :, pad:pad + N]
            obj_g[:] = 0
            rec.backprojection(obj_g, sino_g, stream)
            obj_g.get(out=buf)
            stream.synchronize()
            tc += time.time() - t
            pend[i % 2] = writer.submit(write, buf, z0, nsl)
            i += 1
        print(f"  [rank {RANK}] block {ib + 1}/{len(mine)} rows [{bz0},{bz1})  "
              f"read={tr:.0f}s fbp={tc:.0f}s write={tw:.0f}s "
              f"elapsed={time.time() - t0:.0f}s", flush=True)
    for f_ in pend:
        if f_ is not None:
            tw += f_.result()
    if REMOTE:
        COMM.Barrier()
        if RANK == 0:
            fo.fsync()
    else:
        os.fsync(fo)
        os.close(fo)
    for ex in (reader, writer, wpool):
        ex.shutdown()
    if src is not None:
        src.close()
    print(f"  [rank {RANK}] done: read={tr:.0f}s fbp={tc:.0f}s write={tw:.0f}s "
          f"total={time.time() - t0:.0f}s", flush=True)
    COMM.Barrier()
    log(f"wrote {NOUT} slices to {out_fn} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
