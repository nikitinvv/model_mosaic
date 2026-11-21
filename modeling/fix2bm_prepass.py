#!/usr/bin/env python
"""Pre-pass for the 2-BM flat-field fix (see processing/fix_2bm.py).

The fix needs whole projections (weights fitted per projection, stripe
profiles along tilted lines with a z high-pass), while stitch_fold.py works on
row slabs, so the per-projection quantities are computed here once per scan:

  {path}/fix2bm/fix2bm_{scan}.h5
     dark   (H, W)          mean dark
     M      (H, W)          mean dark-subtracted flat (all flats in the file)
     EF     (K, H, W)       leading eigenflats (sign fixed, reproducible)
     w      (NT, K)         dynamic-flat weights per projection
     prof_blk (NZB, NT, NB, ZB)  high-passed stripe profiles (-log) per projection,
                            in blocks of ZB detector rows (row r = block r // ZB,
                            position r % ZB): a row slab is 2-3 contiguous reads
     attrs: angle (stripe tilt, deg), nblocks, sigma, spectrum, ...

stitch_fold.py --fix2bm {path}/fix2bm then uses flat_i = M + w_i.EF and
subtracts the stripe map built from prof.

Roles:
  --init     per scan: dark, flats -> M, EF, stripe tilt; allocate w, prof_blk
             (CPU only; run on a machine that sees the files, e.g. tomo4 for /gdata)
  --worker   one process per GPU; jobs = (scan, block of projections), round robin.
             Locally (mpirun env rank/size) or under gio/run.py (files on /gdata
             reached through the I/O servers on tomo4 + tomdet)
  --finish   check that every job left its marker
"""
import argparse
import os
import sys
import time

import h5py
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from processing import fix_2bm  # noqa: E402
import gio_h5  # noqa: E402

ZB = 64   # rows per profile block


def log(*a):
    print(*a, flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--suffix", default="", help="file name after the scan number, e.g. _fixed")
    p.add_argument("--scans", type=int, nargs="+", required=True)
    p.add_argument("--neigen", type=int, default=2)
    p.add_argument("--nblocks", type=int, default=16)
    p.add_argument("--sigma", type=float, default=60, help="z high-pass of the profiles (px)")
    p.add_argument("--tilt", default="auto", help="stripe tilt (deg) or 'auto' (from the flats)")
    p.add_argument("--block", type=int, default=32, help="projections per job")
    p.add_argument("--shared-flats", type=int, default=0, metavar="N",
                   help="N > 0: one set of eigenflats from the first N flats of EVERY scan "
                        "(each minus its scan's dark), shared by all scans; 0 = per scan")
    p.add_argument("--path", required=True)
    p.add_argument("--out-dir", default=None, help="where fix2bm_*.h5 go (default PATH/fix2bm)")
    p.add_argument("--marker-dir", default=None,
                   help="job markers (default OUT_DIR/done); must be visible to all ranks")
    role = p.add_mutually_exclusive_group(required=True)
    role.add_argument("--init", action="store_true")
    role.add_argument("--worker", action="store_true")
    role.add_argument("--finish", action="store_true")
    return p.parse_args()


def pwrite_all(fd, buf, off):
    mv = memoryview(buf).cast("B")
    pos = 0
    while pos < len(mv):
        pos += os.pwrite(fd, mv[pos:], off + pos)


def contiguous(g, name, shape):
    """Early-allocated contiguous float32 dataset (written later with pwrite)."""
    dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
    dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
    h5py.h5d.create(g.id, name.encode(), h5py.h5t.IEEE_F32LE,
                    h5py.h5s.create_simple(shape), dcpl=dcpl).close()


def main():
    a = parse()
    out_dir = a.out_dir or f"{a.path}/fix2bm"
    files = {s: f"{a.raw_dir}/{a.prefix}{s:03d}{a.suffix}.h5" for s in a.scans}
    outs = {s: f"{out_dir}/fix2bm_{s:03d}.h5" for s in a.scans}
    done_dir = a.marker_dir or f"{out_dir}/done"
    jobs = []
    for s in a.scans:
        NT = gio_h5.header(files[s], extra=())["shape"][0]
        jobs += [(s, i0, min(i0 + a.block, NT)) for i0 in range(0, NT, a.block)]

    # ------------------------------------------------------------- init
    if a.init:
        os.makedirs(done_dir, exist_ok=True)
        os.makedirs(out_dir, exist_ok=True)
        shared = None
        if a.shared_flats:
            t = time.time()
            Fs = []
            for s in a.scans:
                with h5py.File(files[s], "r") as f:
                    dk = f["exchange/data_dark"][:].astype(np.float32).mean(0)
                    Fs.append(f["exchange/data_white"][:a.shared_flats].astype(np.float32) - dk)
            F = np.concatenate(Fs); del Fs
            M, EF, spec = fix_2bm.eigenflats(F, a.neigen)
            del F
            shared = (M, EF, spec)
            log(f"shared eigenflats from {a.shared_flats} flats x {len(a.scans)} scans: "
                f"spectrum {np.round(spec[:12], 4)}  ({time.time() - t:.0f}s)")
        for s in a.scans:
            if os.path.exists(outs[s]):
                log(f"{outs[s]} exists: keeping it (delete to redo)")
                continue
            t = time.time()
            with h5py.File(files[s], "r") as f:
                NT, H, W = f["exchange/data"].shape
                dark = f["exchange/data_dark"][:].astype(np.float32).mean(0)
                F = f["exchange/data_white"][:].astype(np.float32) if shared is None else None
            if shared is None:
                F -= dark
                M, EF, spec = fix_2bm.eigenflats(F, a.neigen)
                del F
            else:
                M, EF, spec = shared
            if a.tilt == "auto":
                angle, q = fix_2bm.estimate_tilt(M, a.nblocks, a.sigma / 3)
            else:
                angle, q = float(a.tilt), 1.0
            with h5py.File(outs[s] + ".part", "w") as o:
                o["dark"] = dark
                o["M"] = M
                o["EF"] = EF
                contiguous(o, "w", (NT, EF.shape[0]))
                contiguous(o, "prof_blk", (-(-H // ZB), NT, a.nblocks, ZB))
                for k, v in dict(source=files[s], angle=angle, tilt_quality=q,
                                 nblocks=a.nblocks, sigma=a.sigma, neigen=EF.shape[0],
                                 nflats=spec.size, spectrum=spec[:8], zb=ZB, nz=H,
                                 shared=int(shared is not None)).items():
                    o.attrs[k] = v
            os.rename(outs[s] + ".part", outs[s])
            log(f"scan {s}: stripe tilt {angle:.3f} deg (quality {q:.2f}), "
                f"eigenflat spectrum {np.round(spec[:5], 4)}  ({time.time() - t:.0f}s)")
        return

    # ----------------------------------------------------------- finish
    if a.finish:
        left = [j for j in jobs if not os.path.exists(f"{done_dir}/{j[0]:03d}_{j[1]:06d}")]
        if left:
            raise SystemExit(f"INCOMPLETE: {len(left)} of {len(jobs)} jobs missing (first {left[:3]})")
        log(f"DONE: {len(jobs)} jobs, {out_dir}")
        return

    # ----------------------------------------------------------- worker
    import cupy as cp
    from concurrent.futures import ThreadPoolExecutor
    rank, size = gio_h5.rank_size()
    mine = jobs[rank::size]
    log(f"[rank {rank}/{size}] {os.uname().nodename.split('.')[0]} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} {len(mine)} jobs"
        f"{' (gio)' if gio_h5.REMOTE else ''}")
    pool = ThreadPoolExecutor(8)
    cur, gpu, raw, wr = None, None, None, None
    t_start = time.time()
    for n, (s, i0, i1) in enumerate(mine, 1):
        marker = f"{done_dir}/{s:03d}_{i0:06d}"
        if os.path.exists(marker):
            continue
        if s != cur:                                   # load this scan's setup
            if raw is not None:
                raw.close(); wr.close()
            lay = gio_h5._layout(outs[s], ["M", "EF", "dark", "w", "prof_blk"])
            at = gio_h5.attrs(outs[s])
            M = gio_h5.Contig(outs[s], "M", lay).read()
            EF = gio_h5.Contig(outs[s], "EF", lay).read()
            dark = gio_h5.Contig(outs[s], "dark", lay).read()
            gpu = fix_2bm.Fix2bmGPU(M, EF, float(at["angle"]), int(at["nblocks"]),
                                    float(at["sigma"]), dark)
            del M, EF, dark
            offw, offp = lay["w"]["offset"], lay["prof_blk"]["offset"]
            NZB, NTf, NB, zb = lay["prof_blk"]["shape"]
            K = lay["w"]["shape"][1]
            H = int(at["nz"])
            raw = gio_h5.FrameRows(files[s], "exchange/data", pool)
            wr = gio_h5.Writer(outs[s])
            cur = s
        nq = i1 - i0
        ws = np.empty((nq, K), np.float32)
        ps = np.zeros((nq, NB, NZB * zb), np.float32)
        for q in range(nq):
            ws[q], ps[q, :, :H] = gpu.process(raw.frame(i0 + q))
        if K:
            wr.pwrite(offw + i0 * K * 4, ws)
        for b in range(NZB):                            # (nq, NB, ZB) piece of block b
            piece = np.ascontiguousarray(ps[:, :, b * zb:(b + 1) * zb])
            wr.pwrite(offp + ((b * NTf + i0) * NB * zb) * 4, piece)
        wr.fsync()
        open(marker, "w").close()
        if n % 10 == 0 or n == len(mine):
            log(f"[rank {rank}] {n}/{len(mine)} jobs, scan {s} [{i0},{i1}) "
                f"w={np.round(ws[0], 1)}  {time.time() - t_start:.0f}s")
    if raw is not None:
        raw.close(); wr.close()
    cp.get_default_memory_pool().free_all_blocks()
    log(f"[rank {rank}] finished after {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
