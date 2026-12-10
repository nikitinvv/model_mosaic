#!/usr/bin/env python
"""Tiles -> gains, stitch, fold 360->180, Paganin, -log -> paganin_sino.h5, by angles.

    mpiexec ... python stitch_paganin.py --tiles DIR/L7_r1.h5:0:0 DIR/L7_r2.h5:0:3921 ... \
        --center 439 --match-fold 51 --energy 50 --voxelsize 0.4596e-6 --distance 0.42 \
        --alpha 1e-4 --out DIR/paganin_sino.h5

Unit = (band of rows + Paganin halo, block of angles).  Output (NH, Z, Ns), rows padded
to Ns (multiple of 64, attr width = N) for page-aligned O_DIRECT writes."""
import argparse
import errno
import os
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def smootherstep(t):
    t = np.clip(t, 0, 1)
    return t**5 * (126 - 420*t + 540*t**2 - 315*t**3 + 70*t**4)


def blend_weights(starts, H, m):
    """(H,) weights per tile start along one axis: smootherstep across overlaps, sum 1."""
    Z = starts[-1] + H
    w = {}
    for p in starts:
        x = np.arange(p, p + H, dtype=np.float64)
        wp = np.ones(H)
        for q in starts:
            if q == p:
                continue
            if q < p < q + H:                     # q above: rise
                a, b = p + m, q + H - m
                wp = np.minimum(wp, smootherstep((x - a) / max(b - a, 1)))
            elif p < q < p + H:                   # q below: fall
                a, b = q + m, p + H - m
                wp = np.minimum(wp, smootherstep((b - x) / max(b - a, 1)))
        w[p] = wp
    tot = np.zeros(Z)
    for p in starts:
        tot[p:p + H] += w[p]
    if (tot <= 0).any():
        raise SystemExit("uncovered rows; reduce --margin")
    return {p: (w[p] / tot[p:p + H]).astype(np.float32) for p in starts}, Z


def fold_geometry(c, W):
    half = max(c, W - c)
    return 2 * half, half - c, half + c - (W - 1)


def fold_weights(N, W, x0d, x0m):
    """Fold weights (smootherstep in the overlap) and the nearest covered column."""
    X = np.arange(N)
    cov_d = (X >= x0d) & (X < x0d + W)
    cov_m = (X >= x0m) & (X < x0m + W)
    wd, wm = cov_d.astype(np.float32), cov_m.astype(np.float32)
    both = cov_d & cov_m
    lo, hi = X[both][0], X[both][-1] + 1
    s = smootherstep((X[both] - lo + 0.5) / (hi - lo)).astype(np.float32)
    wd[both] = s if x0d > x0m else 1 - s
    wm[both] = 1 - wd[both]
    covered = cov_d | cov_m
    cidx = np.flatnonzero(covered)
    j = np.searchsorted(cidx, X)
    r = cidx[np.clip(j, 0, len(cidx) - 1)]
    l = cidx[np.clip(j - 1, 0, len(cidx) - 1)]
    nearest = np.where(np.abs(l - X) < np.abs(r - X), l, r)
    return wd, wm, covered, nearest


def parse():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles", nargs="+", required=True, help="FILE:row:col (stitched position)")
    p.add_argument("--center", type=float, required=True, help="rotation axis, tomocupy convention")
    p.add_argument("--match-overlap", type=int, default=501, help="angles to smooth ring gains over")
    p.add_argument("--match-level", type=int, default=501, help="angles to smooth level gains over")
    p.add_argument("--match-fold", type=int, default=0, help="angles to smooth the fold gain over; 0 = off")
    p.add_argument("--margin", type=int, default=64)
    p.add_argument("--hmargin", type=int, default=64)
    p.add_argument("--energy", type=float, required=True, help="keV")
    p.add_argument("--voxelsize", type=float, required=True, help="m")
    p.add_argument("--distance", type=float, required=True, help="m")
    p.add_argument("--alpha", type=float, required=True)
    p.add_argument("--band-rows", type=int, default=2048, help="output rows per band")
    p.add_argument("--halo", type=int, default=-1, help="rows; -1 = 10 x Paganin decay length")
    p.add_argument("--block", type=int, default=16, help="output angles per block")
    p.add_argument("--io-threads", type=int, default=32, help="threads for reading and for writing")
    p.add_argument("--out", required=True)
    return p.parse_args()


def pread_full(fd, mv, pos):
    got = 0
    while got < len(mv):
        n = os.preadv(fd, [mv[got:]], pos + got)
        if n <= 0:
            raise IOError(f"short read at {pos + got}")
        got += n


def main():
    from mpi4py import MPI
    import cupy as cp
    import gio_h5

    a = parse()
    comm = MPI.COMM_WORLD
    rank, size = comm.rank, comm.size
    t_start = time.time()

    def log(*x):
        if rank == 0:
            print(*x, flush=True)

    files = [t.rsplit(":", 2)[0] for t in a.tiles]
    names = [os.path.basename(f).rsplit(".", 1)[0] for f in files]
    if len(set(names)) < len(names):
        raise SystemExit("tile file names must differ")
    tiles = [(nm, int(t.rsplit(":", 2)[1]), int(t.rsplit(":", 2)[2])) for nm, t in zip(names, a.tiles)]

    # metadata: rank 0 reads, everyone else gets it by broadcast
    meta = None
    if rank == 0:
        info = []
        for fn in files:
            with gio_h5.retry(h5py.File, fn, "r") as f:
                d = f["exchange/data"]
                th = f["exchange/theta"][:].astype(np.float64)
                if d.chunks is None:              # old tiles: frame by frame
                    info.append((d.shape, int(d.id.get_offset())))
                elif "block_base" in d.attrs:     # tiles in blocks
                    info.append((d.shape, ("blocked", int(d.attrs["block_base"]), tuple(d.chunks))))
                else:
                    raise SystemExit(f"{fn}: chunked but not a blocked tile")
        import gains
        rws = sorted({r for _, r, _ in tiles})
        levels = [[s for s, r, c in sorted(tiles, key=lambda t: t[2]) if r == rr] for rr in rws]
        # gains: computed once per run and kept next to the output (resubmits reuse them);
        # the big arrays go to .npy files that every rank maps (no multi-GB broadcast)
        gfn = a.out + ".gains"
        key = str([levels, a.center, a.match_overlap, a.match_level, a.match_fold])
        ok = False
        if os.path.exists(gfn + ".npz"):
            with np.load(gfn + ".npz") as z:
                ok = str(z["key"]) == key
        if ok:
            log(f"gains from {gfn}.*")
        else:
            g = gains.compute(levels, dict(zip(names, files)), a.center,
                              a.match_overlap, a.match_level, a.match_fold, log=log)
            np.save(gfn + "_gain.npy", g["gain"])
            np.save(gfn + "_fold.npy", g["fold"])
            np.savez(gfn + ".npz", key=key, scans=g["scans"], band_rows=g["band_rows"])
            del g
        meta = (info, th, bool(np.any(np.load(gfn + "_fold.npy", mmap_mode="r"))))
    info, theta, has_fold = comm.bcast(meta, root=0)
    gfn = a.out + ".gains"
    with np.load(gfn + ".npz") as z:
        gz = {"scans": z["scans"], "band_rows": int(z["band_rows"]),
              "gain": np.load(gfn + "_gain.npy", mmap_mode="r"),
              "fold": np.load(gfn + "_fold.npy", mmap_mode="r")}
    NT, H, W = info[0][0]
    if any(sh != (NT, H, W) for sh, _ in info):
        raise SystemExit("tiles differ in shape")

    rows = sorted({r for _, r, _ in tiles})
    cols = sorted({c for _, _, c in tiles})
    wz, Z = blend_weights(rows, H, a.margin)
    wx, Wv = blend_weights(cols, W, a.hmargin)
    c = int(a.center)
    left = c < Wv // 2
    if left:
        c -= 1
    N, x0d, x0m = fold_geometry(c, Wv)
    wd, wm, covered, nearest = fold_weights(N, Wv, x0d, x0m)
    i180 = int(np.argmin(np.abs(theta - (theta[0] + 180))))
    NH = min(i180, NT - i180)
    dst_d = slice(max(x0d, 0), min(x0d + Wv, N)); src_d = slice(dst_d.start - x0d, dst_d.stop - x0d)
    dst_m = slice(max(x0m, 0), min(x0m + Wv, N)); src_m = slice(dst_m.start - x0m, dst_m.stop - x0m)
    uncov = np.flatnonzero(~covered)
    uncov_src = nearest[uncov]

    # Paganin constants and the halo
    lam = 1.24e-9 / a.energy
    coef = np.float32(lam * a.distance / (4 * np.pi))
    pad_pix = int(np.ceil(np.pi * lam * a.distance / a.voxelsize ** 2))
    decay = np.sqrt(coef / a.alpha) / (2 * np.pi * a.voxelsize)      # filter decay length, px
    halo = a.halo if a.halo >= 0 else max(64, int(np.ceil(10 * decay)))

    # bands of output rows, each with its halo and the tiles covering it
    bands = []
    for b0 in range(0, Z, a.band_rows):
        b1 = min(b0 + a.band_rows, Z)
        r0, r1 = (0, Z) if a.band_rows >= Z else (max(0, b0 - halo), min(Z, b1 + halo))
        use = [k for k, (_, p, _) in enumerate(tiles) if p < r1 and p + H > r0]
        trows = {k: (max(r0, tiles[k][1]) - tiles[k][1], min(r1, tiles[k][1] + H) - tiles[k][1]) for k in use}
        bands.append(dict(b0=b0, b1=b1, r0=r0, r1=r1, use=use, trows=trows))

    # gains (NT, nb) per tile -> per row: linear between band centres
    gsc = [str(x) for x in gz["scans"]]
    gt = [gz["gain"][gsc.index(s)] for s in names]           # (NT, nb) each
    zr = gz["band_rows"]
    nbg = gt[0].shape[1]
    centres = (np.arange(nbg) + 0.5) * zr
    M = np.stack([np.interp(np.arange(H), centres, np.eye(nbg)[k]) for k in range(nbg)], 1)  # (H, nbg)
    Mg = cp.asarray(M.astype(np.float32))
    lev_of = {r: i for i, r in enumerate(rows)}
    fold_lr = gz["fold"]                                       # (nlevels, NH, nbg)

    # output, created by rank 0
    Ns = N + -N % 64                # stored row length: page-aligned 16-angle pieces
    row_b = Ns * 4
    B = a.block
    ct_max = max(B, (2**31 - 4096) // row_b // B * B)          # chunk angles: < 2 GiB and a
    per = -(-NH // -(-NH // ct_max))                            # multiple of B; equal chunks,
    CT = min(NH, -(-per // B) * B)                              # no mostly empty last one
    part, done = a.out + ".part", a.out + ".part.done"
    if os.path.exists(a.out):
        log(f"{a.out} exists: nothing to do")
        return
    if rank == 0:
        ok = False
        if os.path.exists(part):
            with h5py.File(part, "r") as f:
                ok = f["exchange/data"].shape == (NH, Z, Ns) and f["exchange/data"].chunks == (CT, 1, Ns)
        if not ok:
            shutil.rmtree(done, ignore_errors=True)
            if os.path.exists(part):
                os.remove(part)
            gio_h5.wide_stripe(part)          # one big file: all storage servers
            with h5py.File(part, "w", alignment_threshold=1, alignment_interval=4096) as f:
                gr = f.create_group("exchange")
                dc = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
                dc.set_chunk((CT, 1, Ns))
                dc.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
                dc.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
                ds = h5py.Dataset(h5py.h5d.create(gr.id, b"data", h5py.h5t.IEEE_F32LE,
                                                  h5py.h5s.create_simple((NH, Z, Ns)), dcpl=dc))
                ds.attrs["layout"] = "sino"
                ds.attrs["axis_column"] = N // 2
                ds.attrs["width"] = N
                ds.attrs["real_rows"] = Z
                gr.create_dataset("theta", data=theta[:NH].astype(np.float32))
        os.makedirs(done, exist_ok=True)
    comm.Barrier()
    ooff = None
    if rank == 0:
        with gio_h5.retry(h5py.File, part, "r") as f:
            did = f["exchange/data"].id
            ooff = {}                     # one pass over the chunk index
            did.chunk_iter(lambda ci: ooff.__setitem__((ci.chunk_offset[0], ci.chunk_offset[1]), ci.byte_offset))
    ooff = comm.bcast(ooff, root=0)

    # each rank takes a contiguous range of angle blocks (in every band), so no two
    # nodes write into the same file stripe
    jb = list(range(0, NH, B))
    units = [(bi, j0) for bi in range(len(bands)) for j0 in jb]
    mark = lambda bi, j0: f"{done}/{bi:03d}_{j0:07d}"
    # the units left (resume: some are done), in angle order, split evenly: each rank a
    # contiguous range of angles, so no two nodes write into the same file stripe
    if rank == 0:                     # one listing of the markers, not a lookup per unit
        have = set(os.listdir(done))
        todo = sorted((u for u in units if os.path.basename(mark(*u)) not in have), key=lambda u: (u[1], u[0]))
    todo = comm.bcast(todo if rank == 0 else None, root=0)
    mine = sorted(todo[len(todo) * rank // size:len(todo) * (rank + 1) // size])   # band by band
    log(f"{len(tiles)} tiles ({len(rows)} levels x {len(cols)} rings) {NT} angles, frame {H}x{W}; "
        f"stitched {Z} x {Wv}, fold N={N} ({'left' if left else 'right'} axis), {NH} angles out; "
        f"{len(bands)} band(s) of <= {a.band_rows} rows, halo {halo} (Paganin decay {decay:.0f} px); "
        f"blocks of {B}: {len(units)} units, {size} ranks"
        f"{', fold gains' if has_fold else ''}")

    hcache = {}

    def paganin_filter(nzp, npx):
        if (nzp, npx) not in hcache:
            fy = cp.fft.fftfreq(nzp, d=a.voxelsize).astype(cp.float32)
            fx = cp.fft.rfftfreq(npx, d=a.voxelsize).astype(cp.float32)
            hcache[(nzp, npx)] = (np.float32(a.alpha) / (coef * (fx[None, :] ** 2 + fy[:, None] ** 2)
                                                         + np.float32(a.alpha))).astype(cp.float32)
        return hcache[(nzp, npx)]

    def pads(n):
        p_ = int((2 ** int(np.ceil(np.log2(n + pad_pix))) - n) * 0.5)
        return p_, n + 2 * p_

    wz_g = {p: cp.asarray(w) for p, w in wz.items()}
    wx_g = {cc: cp.asarray(w) for cc, w in wx.items()}
    wd_g, wm_g = cp.asarray(wd), cp.asarray(wm)
    uncov_g, uncov_src_g = cp.asarray(uncov), cp.asarray(uncov_src)
    scale = np.float32(1 / (1 + 1e-5))      # as stitch_fold (flat 1 + 1e-5)

    # O_DIRECT (no page cache) where the file system allows it; buffered otherwise
    PAGE = 4096

    def open_direct(fn, flags):
        try:
            return os.open(fn, flags | os.O_DIRECT)
        except OSError:
            return os.open(fn, flags)

    def aligned(nbytes):
        b = np.empty(nbytes + PAGE, np.uint8)
        o = -b.ctypes.data % PAGE
        return b[o:o + nbytes]

    fds = [os.open(fn, os.O_RDONLY) for fn in files]
    fdd = [open_direct(fn, os.O_RDONLY) for fn in files]
    fout = [os.open(part, os.O_WRONLY), open_direct(part, os.O_WRONLY)]     # buffered, O_DIRECT

    # Eagle can drop a node for a while (I/O error, "transport endpoint shutdown"):
    # wait, reopen the files (once for all threads) and try again
    RETRY = {errno.EIO, errno.ESHUTDOWN, errno.ETIMEDOUT, errno.ENOTCONN, errno.EBADF}
    lock, gen = threading.Lock(), [0]

    def reopen(seen):
        with lock:
            if gen[0] == seen:
                for k, fn in enumerate(files):
                    fds[k], fdd[k] = os.open(fn, os.O_RDONLY), open_direct(fn, os.O_RDONLY)
                fout[:] = [os.open(part, os.O_WRONLY), open_direct(part, os.O_WRONLY)]
                gen[0] += 1

    def retry(fn, *args, tries=20, wait=15):
        for i in range(tries):
            g = gen[0]
            try:
                return fn(*args)
            except OSError as e:
                if e.errno not in RETRY or i == tries - 1:
                    raise
                print(f"  [rank {rank}] {e}: retry {i + 1}/{tries - 1} in {wait} s", flush=True)
                time.sleep(wait)
                reopen(g)
    rpool = ThreadPoolExecutor(a.io_threads)
    wpool = ThreadPoolExecutor(a.io_threads)
    reader = ThreadPoolExecutor(1)
    writer = ThreadPoolExecutor(1)

    def read_blocks(k, t0, t1, q0, q1):
        """tile k in blocks: the blocks with angles t0..t1, rows q0..q1 (O_DIRECT, parallel)"""
        _, base, (BA, nzc, _) = info[k][1]
        NS = -(-H // nzc)
        cb = BA * nzc * W * 4
        s0, s1 = q0 // nzc, -(-q1 // nzc)
        jobs, out = [], []
        for j in range(t0 // BA, -(-t1 // BA)):
            buf = aligned((s1 - s0) * cb)
            out.append((j, buf))
            for b in range(s0, s1, 16):
                e = min(b + 16, s1)
                jobs.append((buf[(b - s0) * cb:(e - s0) * cb], base + (j * NS + b) * cb))

        def rd(job):
            mv, pos = memoryview(job[0]), job[1]
            n = os.preadv(fdd[k], [mv], pos)
            if n < len(mv):
                pread_full(fds[k], mv[max(n, 0):], pos + max(n, 0))
        list(rpool.map(lambda jb: retry(rd, jb), jobs))
        return ("blocked", t0, t1, q0, q1, s0, BA, nzc, out)

    def to_gpu(x):
        """read result -> (frames (n, rows * W) on the GPU, start per frame, length)"""
        if not isinstance(x[0], str):
            return cp.asarray(x[0]), x[1], x[2]
        _, t0, t1, q0, q1, s0, BA, nzc, out = x
        parts = []
        for j, buf in out:
            g_ = cp.asarray(buf.view(np.float32).reshape(-1, BA, nzc, W))
            a0, a1 = max(t0, j * BA) - j * BA, min(t1, (j + 1) * BA) - j * BA
            g_ = g_[:, a0:a1].transpose(1, 0, 2, 3).reshape(a1 - a0, -1, W)
            parts.append(g_[:, q0 - s0 * nzc:q1 - s0 * nzc])
            del g_
        fr = cp.ascontiguousarray(cp.concatenate(parts)).reshape(t1 - t0, -1)
        return fr, [0] * (t1 - t0), fr.shape[1]

    def read_range(k, t0, t1, q0, q1):
        """tile k, angles t0..t1, rows q0..q1: per frame one O_DIRECT read of the
        page-aligned range around it -> (frames (n, A/4) float32, start per frame, length)"""
        if isinstance(info[k][1], tuple):
            return read_blocks(k, t0, t1, q0, q1)
        L = (q1 - q0) * W * 4
        offs = [info[k][1] + ((t0 + i) * H + q0) * W * 4 for i in range(t1 - t0)]
        A = -(-(L + PAGE - 1) // PAGE) * PAGE
        buf = aligned((t1 - t0) * A)

        def rd(i):
            sh = offs[i] % PAGE
            mv = memoryview(buf[i * A:(i + 1) * A])
            n = os.preadv(fdd[k], [mv], offs[i] - sh)
            if n < sh + L:                       # short (end of file): finish buffered
                pread_full(fds[k], mv[sh + max(n - sh, 0):sh + L], offs[i] + max(n - sh, 0))
        list(rpool.map(lambda i: retry(rd, i), range(t1 - t0)))
        return buf.view(np.float32).reshape(t1 - t0, A // 4), [o % PAGE // 4 for o in offs], L // 4

    def read_unit(u):
        bi, j0 = u
        bd = bands[bi]
        j1 = min(j0 + B, NH)
        ta = (j0 + i180, j1 + i180) if left else (j0, j1)        # direct half
        tb = (j0, j1) if left else (j0 + i180, j1 + i180)        # mirror half
        t = time.time()
        d = {k: read_range(k, *ta, *bd["trows"][k]) for k in bd["use"]}
        m = {k: read_range(k, *tb, *bd["trows"][k]) for k in bd["use"]}
        return bi, j0, j1, ta, tb, d, m, time.time() - t

    def strip(bd, raw, t_abs, jj):
        """stitched rows r0..r1 x Wv at angle t_abs"""
        r0, r1 = bd["r0"], bd["r1"]
        acc = cp.zeros((r1 - r0, Wv), cp.float32)
        for k in bd["use"]:
            s, p, cc = tiles[k]
            q0, q1 = bd["trows"][k]
            g, st, L4 = raw[k]
            x = g[jj, st[jj]:st[jj] + L4].reshape(q1 - q0, W)
            x = x * (Mg[q0:q1] @ cp.asarray(gt[k][t_abs].astype(np.float32)))[:, None]
            acc[p + q0 - r0:p + q1 - r0, cc:cc + W] += x * (wz_g[p][q0:q1, None] * wx_g[cc][None, :])
        return acc * scale

    def fold_rows(bd, j):
        """fold log-ratio per stitched row, blended over levels"""
        r0, r1 = bd["r0"], bd["r1"]
        lr = cp.zeros(r1 - r0, cp.float32)
        for p in rows:
            q0, q1 = max(r0, p) - p, min(r1, p + H) - p
            if q0 < q1:
                band = Mg[q0:q1] @ cp.asarray(fold_lr[lev_of[p]][j].astype(np.float32))
                lr[p + q0 - r0:p + q1 - r0] += band * wz_g[p][q0:q1]
        return lr

    def write_unit(out, bd, bi, j0, j1):
        """out (rows, B, Ns): per row one write of the block's angles (contiguous in the
        file since CT is a multiple of B); O_DIRECT when page-aligned"""
        tw = time.time()
        tc = j0 // CT * CT
        nb = (j1 - j0) * row_b

        def wr(z):
            mv = memoryview(out[z - bd["b0"], :j1 - j0]).cast("B")
            pos = ooff[(tc, z)] + (j0 - tc) * row_b
            direct = pos % PAGE == 0 and nb % PAGE == 0 and out[z - bd["b0"]].ctypes.data % PAGE == 0
            n_ = os.pwrite(fout[1] if direct else fout[0], mv, pos)
            while n_ < nb:
                n_ += os.pwrite(fout[0], mv[n_:], pos + n_)

        def all_rows():                # retried as a whole: a dropped node may lose buffered rows
            list(wpool.map(wr, range(bd["b0"], bd["b1"])))
            os.fsync(fout[0])
        retry(all_rows)
        open(mark(bi, j0), "w").close()
        return time.time() - tw

    t_rd = t_cp = t_wr = 0.0
    pend = None
    nxt = reader.submit(read_unit, mine[0]) if mine else None
    try:
        for n_done, _ in enumerate(mine, 1):
            bi, j0, j1, ta, tb, rd, rm, dt = nxt.result()
            t_rd += dt
            nxt = reader.submit(read_unit, mine[n_done]) if n_done < len(mine) else None
            t = time.time()
            bd = bands[bi]
            R = bd["r1"] - bd["r0"]
            pz, NZP = pads(R)
            px, NP = pads(N)
            Hf = paganin_filter(NZP, NP)
            nr = bd["b1"] - bd["b0"]
            out = aligned(nr * B * row_b).view(np.float32).reshape(nr, B, Ns)
            out[:, :, N:] = 0
            dg = {k: to_gpu(x) for k, x in rd.items()}
            mg = {k: to_gpu(x) for k, x in rm.items()}
            del rd, rm
            c0, c1 = bd["b0"] - bd["r0"], bd["b1"] - bd["r0"]       # the band within its strip
            for jj in range(j1 - j0):
                pd = strip(bd, dg, ta[0] + jj, jj)
                pm = strip(bd, mg, tb[0] + jj, jj)[:, ::-1]
                if has_fold:
                    lr = fold_rows(bd, j0 + jj)[:, None]
                    pd *= cp.exp(lr / 2)
                    pm *= cp.exp(-lr / 2)
                o = cp.zeros((R, N), cp.float32)
                o[:, dst_d] += pd[:, src_d] * wd_g[dst_d]
                o[:, dst_m] += pm[:, src_m] * wm_g[dst_m]
                if len(uncov):
                    o[:, uncov_g] = o[:, uncov_src_g]
                del pd, pm
                if pz or px:
                    o = cp.pad(o, ((pz, pz), (px, px)), mode="edge")
                f_ = cp.fft.rfft2(o)
                del o
                f_ *= Hf
                r = cp.fft.irfft2(f_, s=(NZP, NP))
                del f_
                r = r[pz + c0:pz + c1, px:px + N]
                cp.clip(r, 1e-6, None, out=r)
                out[:, jj, :N] = (-cp.log(r)).get()
                del r
            del dg, mg
            cp.get_default_memory_pool().free_all_blocks()
            t_cp += time.time() - t
            if pend is not None:
                t_wr += pend.result()
            pend = writer.submit(write_unit, out, bd, bi, j0, j1)
            print(f"  [rank {rank}] unit {n_done}/{len(mine)} band {bi} rows [{bd['b0']},{bd['b1']}) "
                  f"angles [{j0},{j1}) read={t_rd:.0f}s comp={t_cp:.0f}s write={t_wr:.0f}s "
                  f"elapsed={time.time() - t_start:.0f}s", flush=True)
        if pend is not None:
            t_wr += pend.result()
    finally:
        for ex in (reader, writer, rpool, wpool):
            ex.shutdown(wait=True)
        for fd in fds + fdd + fout:
            os.close(fd)
    comm.Barrier()
    if rank == 0:
        have = set(os.listdir(done))
        left_ = [u for u in units if os.path.basename(mark(*u)) not in have]
        if left_:
            raise SystemExit(f"INCOMPLETE: {len(left_)} of {len(units)} units missing")
        os.rename(part, a.out)
        shutil.rmtree(done, ignore_errors=True)
        log(f"DONE -> {a.out} ({NH}, {Z}, {N}) in {time.time() - t_start:.0f}s")
    comm.Barrier()


if __name__ == "__main__":
    from mpi_utils import run_main
    run_main(main)
