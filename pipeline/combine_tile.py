#!/usr/bin/env python
"""One 19-BM tile (ring) from its raw segments -> corrected frames on a uniform
0..360 deg grid (used by tiles_driver.py).  Per 16-row slab: flip, dezinger,
dark/flat, resampling onto the grid, ring removal; also the band stats (--stats).
Output exchange/data (NT, H, W) float32 in blocks of 16 angles x nz rows (big writes).
The ranks of a tile read neighbouring slabs together and exchange rows (big reads)."""
import argparse
import glob
import os
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BA = 16                     # angles per tile block
sys.path.insert(0, HERE)
import gio_h5  # noqa: E402


def missing_markers(done_dir, slabs, tries=15, wait=2.0):
    """slab starts without a marker (re-checked: markers come from other nodes)"""
    for i in range(tries):
        left = [z for z in slabs if not os.path.exists(f"{done_dir}/{z:06d}")]
        if not left or i == tries - 1:
            return left
        time.sleep(wait)


def log(*a):
    print(*a, flush=True)


def parse(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", required=True)
    p.add_argument("--name", required=True, help="tile, e.g. marmoset_s4_L7_r1")
    p.add_argument("--out", required=True, help="output .h5")
    p.add_argument("--flat-pool", nargs="+", default=None,
                   help="files (globs) with data_white; each frame uses the two sets around it "
                        "in time (default: the tile's own flats)")
    p.add_argument("--dark-from", default=None, help="file with the darks if the tile has none")
    p.add_argument("--dtheta", type=float, default=None, help="grid step, deg (default: longest segment's)")
    p.add_argument("--angle-step", type=int, default=1, help="keep every k-th grid angle")
    p.add_argument("--rows", type=int, nargs=2, default=None, help="output rows [R0, R1) only (tests)")
    p.add_argument("--nz", type=int, default=16, help="output rows per slab")
    p.add_argument("--nz-gpu", type=int, default=2, help="rows per GPU pass")
    p.add_argument("--dezinger", type=int, default=5)
    p.add_argument("--dezinger-threshold", type=float, default=5000)
    p.add_argument("--fw-sigma", type=float, default=1.0)
    p.add_argument("--fw-level", type=int, default=7, help="ring removal levels; 0 = off")
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--no-hflip", action="store_true",
                   help="flip the rows only, not the columns (the stage then moves the tiles left to right)")
    p.add_argument("--sync-write", action="store_true",
                   help="write each slab before the next (less memory: no second slab buffer)")
    p.add_argument("--stats", type=int, nargs=3, default=None, metavar=("OVERLAP", "VOVERLAP", "AXIS"),
                   help="store process/band_stats (overlap / axis band means per slab and angle)")
    p.add_argument("--stats-margin", type=int, nargs=2, default=(64, 64), metavar=("ROWS", "COLS"))
    return p.parse_args(argv)


def scalar(v):
    """a value stored as a scalar or as a 1-element array"""
    return np.asarray(v).reshape(-1)[0]


def epoch(v):
    v = scalar(v)
    if isinstance(v, bytes):
        v = v.decode()
    return datetime.strptime(v, "%Y-%m-%dT%H:%M:%S%z").timestamp()


def frame_blocks(f, n_all):
    """per stored frame: '/exchange/data', '/exchange/data_white', ... from
    defaults/HDF5FrameLocation (None if absent or of the wrong length)."""
    if "defaults/HDF5FrameLocation" not in f:
        return None
    loc = f["defaults/HDF5FrameLocation"][:]
    if len(loc) != n_all:
        return None
    return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in loc])


def times_and_stamps(f, nd, nw, NT):
    """camera stamps / times (s, epoch) of the dark, white and data frames."""
    t0 = epoch(f["process/acquisition/start_date"][()])
    if "defaults/CameraFrameStamp" not in f:
        return t0, None, None
    cs = f["defaults/CameraFrameStamp"][:].astype(np.int64)
    ts = (f["defaults/CameraTimeStampSec"][:].astype(np.float64)
          + 1e-6 * f["defaults/CameraTimeStampUsec"][:])
    if len(cs) != nd + nw + NT:
        log(f"  warning: {f.filename}: {len(cs)} stamps for {nd}+{nw}+{NT} frames")
        if len(cs) < NT:
            return t0, None, None
    return t0, cs, t0 + ts


def segment_info(fn, cache_dir=None):
    """None for files without data; else angles/times/kept frames."""
    try:
        f = h5py.File(fn, "r")
    except OSError:
        return None
    with f:
        if "exchange/data" not in f:
            return None
        NT, H, W = f["exchange/data"].shape
        th = f["exchange/theta"][:].astype(np.float64)
        nd = f["exchange/data_dark"].shape[0] if "exchange/data_dark" in f else 0
        nw = f["exchange/data_white"].shape[0] if "exchange/data_white" in f else 0
        step = (th[-1] - th[0]) / (NT - 1) if NT > 1 else 0.0
        if "process/acquisition/rotation/step" in f:     # exact (theta is float32)
            step = float(scalar(f["process/acquisition/rotation/step"][()]))
        t0, cs, tt = times_and_stamps(f, nd, nw, NT)
        t1 = epoch(f["process/acquisition/end_date"][()]) \
            if "process/acquisition/end_date" in f else t0
        s = dict(file=fn, NT=NT, H=H, W=W, nd=nd, nw=nw, step=step,
                 theta0=th[0], t_start=t0)
        if cs is not None:
            # projection frames: by HDF5FrameLocation (robust to flats taken
            # at the end too); else the last NT (darks, flats, then data)
            loc = frame_blocks(f, len(cs))
            if loc is not None and int((loc == "/exchange/data").sum()) == NT:
                isd = loc == "/exchange/data"
                dc, dt = cs[isd], tt[isd]
                isw = loc == "/exchange/data_white"
                tw_ = float(tt[isw].mean()) if isw.any() else None
            else:
                dc, dt = cs[-NT:], tt[-NT:]
                tw_ = float(tt[nd:nd + nw].mean()) if nw else None
            # a stamp not above all earlier ones = the same frame stored again
            prev = np.maximum.accumulate(np.r_[-1, dc[:-1]])
            keep = dc > prev
            s["angle"] = th[0] + dc * step
            s["time"] = dt
            s["keep"] = keep
            s["n_dup"] = int((~keep).sum())
            s["n_missing"] = int(dc[keep][-1] - dc[keep][0] + 1 - keep.sum())
            s["missing_at"] = [int(dc[keep][i]) + 1 for i in np.flatnonzero(np.diff(dc[keep]) > 1)] \
                if s["n_missing"] else []
            s["t_white"] = tw_ if tw_ is not None else t0
        else:
            # no camera stamps: find dropped / repeated frames in the images
            na = int(scalar(f["process/acquisition/rotation/num_angles"][()])) \
                if "process/acquisition/rotation/num_angles" in f else NT
            st, info = stamps_from_images(fn, NT, na, cache_dir)
            keep = st >= 0
            s["angle"] = th[0] + np.where(keep, st, 0) * step
            s["time"] = np.linspace(t0, t1, NT)
            s["keep"] = keep
            s["n_dup"] = int((~keep).sum())
            s["n_missing"] = int(info["n_missing"])
            s["missing_at"] = info["missing_at"]
            s["detect"] = info["note"]
            s["t_white"] = t0
        return s


def stamps_from_images(fn, NT, na, cache_dir):
    """pulse number per frame (-1 = repeat) for files without camera stamps: a gap
    before each repeated frame, further missing frames at the largest jumps."""
    import scan_check
    prof = None
    if cache_dir:
        cf = f"{cache_dir}/{os.path.basename(fn)[:-3]}.npz"
        if os.path.exists(cf) and os.path.getmtime(cf) > os.path.getmtime(fn):
            z = np.load(cf)
            prof = (z["mean"], z["change"], z["same"])
    if prof is None:
        prof = scan_check.profile(fn)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
            np.savez(cf, mean=prof[0], change=prof[1], same=prof[2])
    mean, change, same = prof
    rep = np.flatnonzero(same) + 1                 # stored frame equal to the previous
    keep = np.ones(NT, bool)
    keep[rep] = False
    n_miss = na - int(keep.sum())
    gaps = {}                                       # gap after kept-frame position -> count
    kidx = np.flatnonzero(keep)
    for r in rep:                                   # one gap right before each repeat
        if n_miss - sum(gaps.values()) <= 0:
            break
        i = int(np.searchsorted(kidx, r - 1))       # kept frame r-1 (its position)
        gaps[i] = gaps.get(i, 0) + 1
    left = n_miss - sum(gaps.values())
    note = f"{len(rep)} repeats"
    if left > 0:
        ch = change.copy()
        ch[same] = 0
        pos, ratio = scan_check.missing_positions(ch, left)
        for p_ in pos:
            if p_ < 0:
                i = len(kidx) - 1                   # no clear jump: at the end
            else:
                i = int(np.searchsorted(kidx, p_))
            gaps[i] = gaps.get(i, 0) + 1
        note += ", jumps " + ", ".join(f"{p_}:{ratio[p_]:.2f}" if p_ >= 0 else "end"
                                       for p_ in pos)
    add = np.zeros(len(kidx), np.int64)
    for i, c in gaps.items():
        if i + 1 < len(kidx):
            add[i + 1] += c
    st = np.full(NT, -1, np.int64)
    st[kidx] = np.arange(len(kidx)) + np.cumsum(add)
    missing_at = sorted(int(st[kidx[i]]) + 1 for i in gaps)
    return st, dict(n_missing=max(n_miss, 0), missing_at=missing_at, note=note)


def flat_info(fn, need="exchange/data_white"):
    """darks/flats of a file: count and time"""
    with h5py.File(fn, "r") as f:
        if need not in f:
            raise SystemExit(f"{fn}: no {need} (scan still running?)")
        nw = f["exchange/data_white"].shape[0] if "exchange/data_white" in f else 0
        nd = f["exchange/data_dark"].shape[0] if "exchange/data_dark" in f else 0
        NT = f["exchange/data"].shape[0] if "exchange/data" in f else 0
        t0, cs, tt = times_and_stamps(f, nd, nw, NT)
        tw = float(tt[nd:nd + nw].mean()) if cs is not None and nw else t0
    return dict(file=fn, nw=nw, nd=nd, t_white=tw)


def build_grid(segs, dtheta):
    """grid angles and, per grid angle, global frame ids left/right + weight."""
    if dtheta is None:
        dtheta = max(segs, key=lambda s: s["NT"])["step"]
    half = int(np.ceil(180 / dtheta - 1e-6))
    k = np.arange(half)
    grid = np.concatenate([k * dtheta, 180 + k * dtheta])

    # global frame id = segment offset + data index
    offs = np.cumsum([0] + [s["NT"] for s in segs])
    A, G = [], []
    covered = []                                    # ranges of finer segments
    for si in sorted(range(len(segs)), key=lambda i: segs[i]["step"]):
        s = segs[si]
        idx = np.flatnonzero(s["keep"])
        a = s["angle"][idx]
        m = np.ones(len(a), bool)
        for lo, hi in covered:
            m &= ~((a >= lo) & (a <= hi))
        s["n_overridden"] = int((~m).sum())
        A.append(a[m])
        G.append(offs[si] + idx[m])
        covered.append((a.min(), a.max()))
    A = np.concatenate(A)
    G = np.concatenate(G)
    o = np.argsort(A, kind="stable")
    A, G = A[o], G[o]
    # wrap around: 360 deg = 0 deg
    A = np.r_[A[-1] - 360, A, A[0] + 360]
    G = np.r_[G[-1], G, G[0]]
    j = np.searchsorted(A, grid, side="right")
    l, r = j - 1, j
    gap = A[r] - A[l]
    w = (grid - A[l]) / np.where(gap > 0, gap, 1)
    eps = 1e-2                     # within 1% of a step of a measured angle (float32 theta): take it
    w[w < eps] = 0
    w[w > 1 - eps] = 1
    left, right = G[l], G[r]
    right = np.where(w == 0, left, right)
    left = np.where(w == 1, right, left)
    w = np.where(w == 1, 0, w)
    return dict(dtheta=dtheta, grid=grid, left=left.astype(np.int64),
                right=right.astype(np.int64), w=w.astype(np.float32),
                gap=gap, offs=offs, n_measured=len(A) - 2)


def newest_only(files):
    """A repeated segment (beam loss, short file) is written again under the next plugin id: keep the newest file of each segment."""
    rx = re.compile(r"^(.*_s\d+)_(\d+)\.h5$")
    newest = {}
    for fn in files:
        m = rx.match(fn)
        if m: newest[m.group(1)] = max(newest.get(m.group(1), 0), int(m.group(2)))
    return [fn for fn in files if not rx.match(fn) or int(rx.match(fn).group(2)) == newest[rx.match(fn).group(1)]]


def setup(a):
    # names: {tile}_NNNN.h5 (or _NNN), or {tile}_sK_NNNN.h5 / {tile}_sK_NNN.h5 (segment number K, plugin file number NNNN or NNN)
    pat = f"{a.raw_dir}/{a.name}_[0-9][0-9][0-9][0-9].h5"
    files = sorted(glob.glob(pat) + glob.glob(f"{a.raw_dir}/{a.name}_[0-9][0-9][0-9].h5")
                   + glob.glob(f"{a.raw_dir}/{a.name}_s[0-9]*_[0-9][0-9][0-9][0-9].h5")
                   + glob.glob(f"{a.raw_dir}/{a.name}_s[0-9]*_[0-9][0-9][0-9].h5"))
    files = newest_only(files)
    segs = []
    for fn in files:
        s = segment_info(fn, f"{os.path.dirname(os.path.abspath(a.out))}/scan_check")
        if s is None:
            log(f"  skip {os.path.basename(fn)} (no data)")
            continue
        segs.append(s)
    if not segs:
        raise SystemExit(f"no segments: {pat}")
    H, W = segs[0]["H"], segs[0]["W"]
    if any((s["H"], s["W"]) != (H, W) for s in segs):
        raise SystemExit("segments differ in frame size")
    segs.sort(key=lambda s: s["t_start"])
    dref = flat_info(a.dark_from, "exchange/data_dark") if a.dark_from else \
        next((s for s in segs if s["nd"]), None)
    if dref is None:
        raise SystemExit(f"{a.name}: no darks in its segments; give --dark-from")
    g = build_grid(segs, a.dtheta)
    if a.angle_step > 1:
        half = len(g["grid"]) // 2
        k = np.arange(0, half, a.angle_step)
        sel = np.concatenate([k, half + k])
        for key in ("grid", "left", "right", "w", "gap"):
            g[key] = g[key][sel]
    # flat sets, sorted by acquisition time
    if a.flat_pool:
        names = newest_only(sorted({f for pat in a.flat_pool for f in (glob.glob(pat) or [pat])}))
        fsets = []
        for fn in names:
            try:
                with h5py.File(fn, "r") as f:
                    if "exchange/data_white" not in f or f["exchange/data_white"].shape[0] == 0:
                        continue
            except OSError:
                continue
            try:
                fsets.append(flat_info(fn))
            except (KeyError, OSError, ValueError) as e:   # e.g. a scan still being written
                log(f"  flat pool: skip {os.path.basename(fn)} ({e.__class__.__name__})")
        if not fsets:
            raise SystemExit("--flat-pool: no file with data_white")
    else:
        ref = next((s for s in segs if s["nw"]), None)
        if ref is None:
            raise SystemExit(f"{a.name}: no flats in its segments; give --flat-pool")
        fsets = [ref]
    fsets = sorted(fsets, key=lambda x: x["t_white"])
    T = np.array([x["t_white"] for x in fsets])
    t = np.concatenate([s["time"] for s in segs])
    if len(T) == 1:
        k0 = np.zeros(len(t), np.int64); v = np.zeros(len(t))
    else:
        k0 = np.clip(np.searchsorted(T, t, side="right") - 1, 0, len(T) - 2)
        v = np.clip((t - T[k0]) / (T[k0 + 1] - T[k0]), 0, 1)
    k1 = np.minimum(k0 + 1, len(T) - 1)
    g["flat_sets"] = fsets
    g["flat_k0"], g["flat_k1"] = k0, k1
    return segs, H, W, dref, g, v.astype(np.float32)


def report(a, segs, H, W, dref, g, v):
    log(f"tile {a.name}: frame {H} x {W}")
    D = g["dtheta"]
    for s in segs:
        ak = s["angle"][s["keep"]]
        a0, a1 = ak[[0, -1]]
        gr_ = g["grid"]
        j_ = np.clip(np.searchsorted(gr_, ak), 1, len(gr_) - 1)
        off = (np.minimum(np.abs(ak - gr_[j_ - 1]), np.abs(ak - gr_[j_])) / D).max()  # to nearest grid angle, steps
        log(f"  {os.path.basename(s['file'])}: {s['NT']} frames, step "
            f"{s['step']:.7f} = {s['step'] / D:.4f} grid steps, off-grid max "
            f"{off:.3f} step, {a0:.4f}..{a1:.4f} deg, dark {s['nd']} white "
            f"{s['nw']}, duplicates {s['n_dup']}, missing {s['n_missing']}"
            f"{' at stamps ' + str(s['missing_at'][:10]) if s['n_missing'] else ''}"
            f", replaced by finer {s.get('n_overridden', 0)}"
            f"{' (no stamps: ' + s['detect'] + ')' if 'detect' in s else ''}, "
            f"{datetime.fromtimestamp(s['t_start']).strftime('%H:%M:%S')}")
    fs, k0, k1 = g["flat_sets"], g["flat_k0"], g["flat_k1"]
    usedk = sorted(set(k0.tolist()) | set(k1.tolist()))
    log(f"  darks from {os.path.basename(dref['file'])}; flats: {len(fs)} set(s) by time, "
        f"this tile uses {len(usedk)}: " + ", ".join(
            f"{os.path.basename(fs[i]['file'])} ({datetime.fromtimestamp(fs[i]['t_white']).strftime('%H:%M:%S')})"
            for i in usedk))
    off = np.cumsum([0] + [s_["NT"] for s_ in segs])
    for si, s_ in enumerate(segs):
        a_, b_ = off[si], off[si + 1]
        log(f"    {os.path.basename(s_['file'])}: between "
            f"{os.path.basename(fs[k0[a_]]['file'])} and {os.path.basename(fs[k1[b_ - 1]]['file'])}, "
            f"v {v[a_]:.3f}..{v[b_ - 1]:.3f}")
    gr, gap, w = g["grid"], g["gap"], g["w"]
    exact = int((w == 0).sum())
    log(f"  grid: step {g['dtheta']:.7f} deg, {len(gr)} angles "
        f"(2 x {len(gr) // 2}), {gr[0]:.4f}..{gr[-1]:.4f}; from "
        f"{g['n_measured']} measured frames: {exact} exact, "
        f"{len(gr) - exact} interpolated")
    big = gap > 1.5 * g["dtheta"]
    if big.any():
        # summarise interpolated stretches
        idx = np.flatnonzero(big)
        runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
        log(f"  {big.sum()} grid angles between frames farther apart than "
            f"1.5 steps (max {gap.max():.4f} deg), {len(runs)} stretches:")
        for rr in runs[:30]:
            log(f"    {gr[rr[0]]:9.4f}..{gr[rr[-1]]:9.4f} deg  max gap "
                f"{gap[rr].max():.4f}")
    log(f"  output ({len(gr)}, {H if not a.rows else a.rows[1] - a.rows[0]}, {W}) float32 "
        f"= {len(gr) * H * W * 4 / 1e12:.2f} TB (full height) -> {a.out}")


def dezinger(x, w, thr):
    """tomocupy remove_outliers on an (n, rows, cols) stack, in place."""
    import cupy as cp
    from cupyx.scipy import ndimage
    if w > 0:
        f = ndimage.median_filter(x, (w, 1, w))
        x[:] = cp.where((x > f) & (x - f > thr), f, x)
        del f
    return x


def geometry(a, plan):
    segs, H, W, dref, g, v = plan
    R0, R1 = a.rows if a.rows else (0, H)
    return len(g["grid"]), R0, R1, list(range(R0, R1, a.nz)), a.out + ".part", a.out + ".done"


def chunks_of(a, W):
    return (BA, a.nz, W)


def block_base(d):
    """offset of block (0, 0); checks that block (j, s) is at base + (j * NS + s) * block size"""
    BA, nz, W = d.chunks
    NS = -(-d.shape[1] // nz)
    cb = BA * nz * W * 4
    if cb % 4096:
        raise SystemExit(f"block of {BA} x {nz} x {W} float32 is not page-aligned")
    off = {}
    d.id.chunk_iter(lambda ci: off.__setitem__((ci.chunk_offset[0] // BA, ci.chunk_offset[1] // nz),
                                               ci.byte_offset))
    base = off[(0, 0)]
    bad = [k for k, o in off.items() if o != base + (k[0] * NS + k[1]) * cb]
    if bad or len(off) != -(-d.shape[0] // BA) * NS:
        raise SystemExit(f"blocks not back to back ({len(bad)} misplaced)")
    return base


def init(a, plan):
    """create OUT.part (space allocated) and the marker dir; keep both to resume"""
    segs, H, W, dref, g, v = plan
    report(a, *plan)
    NTG, R0, R1, slabs, part, done_dir = geometry(a, plan)
    NR = R1 - R0
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if os.path.exists(part):
        with h5py.File(part, "r") as f:
            same = f["exchange/data"].shape == (NTG, NR, W) and f["exchange/data"].chunks == chunks_of(a, W) and (
                not a.stats or ("process/band_stats" in f
                                and f["process/band_stats"].shape == (len(slabs), 5, NTG)))
        if not same:                     # other shape, --nz or --stats: start over
            log(f"  {part} has another layout: redoing the tile")
            os.remove(part)
    if os.path.exists(part):
        log(f"  {part} exists: keeping it and its markers (resume)")
        os.makedirs(done_dir, exist_ok=True)
        fnz = f"{done_dir}/nz"           # markers are named by first row: same --nz only
        old = open(fnz).read().strip() if os.path.exists(fnz) else None
        if old != str(a.nz):
            n_old = sum(x.isdigit() for x in os.listdir(done_dir))
            if n_old:
                log(f"  its {n_old} slab markers were made with --nz {old}, now {a.nz}: redoing the tile")
            shutil.rmtree(done_dir, ignore_errors=True)
            os.makedirs(done_dir, exist_ok=True)
        with open(fnz, "w") as fh:
            fh.write(str(a.nz))
        return
    if os.path.exists(a.out):
        raise SystemExit(f"{a.out} exists; delete it to redo")
    shutil.rmtree(done_dir, ignore_errors=True)

    def dcpl(chunks=None):
        p = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        if chunks:
            p.set_chunk(chunks)
        else:
            p.set_layout(h5py.h5d.CONTIGUOUS)
        p.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        p.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        return p
    chunks = chunks_of(a, W)
    with h5py.File(part, "w", libver="latest", alignment_threshold=1, alignment_interval=4096) as f:
        ex = f.create_group("exchange")
        h5py.h5d.create(ex.id, b"data", h5py.h5t.IEEE_F32LE,
                        h5py.h5s.create_simple((NTG, NR, W)), dcpl=dcpl(chunks)).close()
        ex["data"].attrs["block_base"] = block_base(ex["data"])
        if a.stats:
            pgs = f.require_group("process")
            h5py.h5d.create(pgs.id, b"band_stats", h5py.h5t.IEEE_F32LE,
                            h5py.h5s.create_simple((len(slabs), 5, NTG)), dcpl=dcpl()).close()
            for k, val in dict(kinds="right left fold top bottom", overlap=a.stats[0],
                               voverlap=a.stats[1], axis=a.stats[2],
                               margin=a.stats_margin[0], hmargin=a.stats_margin[1],
                               slab_rows=a.nz, rows=(R0, R1), H=H, W=W).items():
                pgs["band_stats"].attrs[k] = val
        ex.create_dataset("theta", data=g["grid"].astype(np.float32))
        ex.create_dataset("data_dark", data=np.zeros((1, NR, W), np.float32))
        ex.create_dataset("data_white", data=np.ones((1, NR, W), np.float32))
        pg = f.create_group("process/grid")
        for k in ("left", "right", "w"):
            pg.create_dataset(k, data=g[k])
        pg.create_dataset("frame_offsets", data=g["offs"])
        pg.create_dataset("flat_v", data=v)
        for k, val in dict(
                tile=a.name,
                segments=" ".join(os.path.basename(s["file"]) for s in segs),
                dtheta=g["dtheta"], rows=(R0, R1),
                darks=os.path.basename(dref["file"]),
                flats=" ".join(os.path.basename(x["file"]) for x in g["flat_sets"]),
                flip="vertical" if a.no_hflip else "vertical and horizontal",
                dezinger=a.dezinger, dezinger_threshold=a.dezinger_threshold,
                stripe=f"fw sigma={a.fw_sigma} sym16 level={a.fw_level}",
                content="dark-flat corrected transmission (no -log), flipped, dezinger, "
                        "ring removal, segments resampled onto the grid").items():
            ex["data"].attrs[k] = val
    os.makedirs(done_dir, exist_ok=True)
    with open(f"{done_dir}/nz", "w") as fh:
        fh.write(str(a.nz))
    log(f"  init done: {part}")


def finish(a, plan):
    """check the markers, rename OUT.part -> OUT"""
    NTG, R0, R1, slabs, part, done_dir = geometry(a, plan)
    left_ = missing_markers(done_dir, slabs)
    if left_:
        raise SystemExit(f"INCOMPLETE: {len(left_)} of {len(slabs)} slabs missing (first {left_[:5]})")
    os.rename(part, a.out)
    shutil.rmtree(done_dir, ignore_errors=True)
    log(f"DONE -> {a.out}")


def layouts(a, plan):
    """(path, dataset) a worker opens: .part, darks, raw segments, flat sets used"""
    segs, H, W, dref, g, v = plan
    used = np.unique(np.concatenate([g["left"], g["right"]]))
    kset = sorted(set(g["flat_k0"][used].tolist()) | set(g["flat_k1"][used].tolist()))
    return ([(a.out + ".part", "exchange/data"), (dref["file"], "exchange/data_dark")]
            + [(s["file"], "exchange/data") for s in segs]
            + [(g["flat_sets"][k]["file"], "exchange/data_white") for k in kset]
            + ([(a.out + ".part", "process/band_stats")] if a.stats else []))


def work(a, plan, rank, size, comm):
    """rounds of `size` neighbouring slabs, rank r takes the r-th; a marker per slab"""
    import cupy as cp
    import remove_stripe                      # tomocupy's fw ring filter
    from mpi4py import MPI
    segs, H, W, dref, g, v = plan
    NTG, R0, R1, slabs, part, done_dir = geometry(a, plan)
    NR = R1 - R0
    rounds = [slabs[i:i + size] for i in range(0, len(slabs), size)]
    mine = [r_[rank] for r_ in rounds if len(r_) > rank]
    with h5py.File(part, "r") as f:
        base = int(f["exchange/data"].attrs["block_base"])
    NJ, NS = -(-NTG // BA), -(-NR // a.nz)
    cb = BA * a.nz * W * 4
    stats_off = gio_h5.layout(part, ["process/band_stats"])["process/band_stats"]["offset"] \
        if a.stats else None
    log(f"  [rank {rank}/{size}] {os.uname().nodename.split('.')[0]} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} {len(mine)} slabs")

    # frames each segment must provide (global ids -> per-segment indices)
    offs = g["offs"]
    used = np.unique(np.concatenate([g["left"], g["right"]]))
    seg_frames = [used[(used >= offs[si]) & (used < offs[si + 1])] - offs[si] for si in range(len(segs))]
    pos = np.full(offs[-1], -1, np.int64)      # used frame -> row of the stacked array
    pos[used] = np.arange(len(used))
    L_d = cp.asarray(pos[g["left"]])
    R_d = cp.asarray(pos[g["right"]])
    w_d = cp.asarray(g["w"])[:, None, None]
    v_used = v[used]
    fsets = g["flat_sets"]
    k0u, k1u = g["flat_k0"][used], g["flat_k1"][used]
    kset = sorted(set(k0u.tolist()) | set(k1u.tolist()))
    kpos = {k: i for i, k in enumerate(kset)}
    k0p = np.array([kpos[k] for k in k0u], np.int64)
    k1p = np.array([kpos[k] for k in k1u], np.int64)

    pool = ThreadPoolExecutor(a.io_threads)
    wpool = ThreadPoolExecutor(a.io_threads)
    writer = ThreadPoolExecutor(1)
    raws = [gio_h5.FrameRows(s["file"], "exchange/data", pool) for s in segs]
    darkr = gio_h5.FrameRows(dref["file"], "exchange/data_dark", pool)
    whiters = [gio_h5.FrameRows(fsets[k]["file"], "exchange/data_white", pool) for k in kset]
    fo = gio_h5.Writer(part)
    thr = a.dezinger_threshold

    if a.stats:
        OVs, VOVs, Cs = a.stats
        ms, hms = a.stats_margin
        fold = (hms, 2 * Cs - hms) if 2 * Cs <= W else (2 * Cs - W + hms, W - hms)   # symmetric about the axis
        col_bands = [(W - OVs + hms, W - hms), (hms, OVs - hms), fold]
        row_bands = [(ms, VOVs - ms), (H - VOVs + ms, H - ms)]      # absolute tile rows

    def band_means(out, z0):
        """(5, NTG): right / left / fold column bands, top / bottom rows (0 if none)"""
        nz = out.shape[1]
        res = np.zeros((5, NTG), np.float32)
        for i, (c0, c1) in enumerate(col_bands):
            res[i] = out[:, :, c0:c1].mean((1, 2), dtype=np.float64)
        for i, (r0, r1) in enumerate(row_bands):
            lo, hi = max(r0, z0) - z0, min(r1, z0 + nz) - z0
            if lo < hi:
                res[3 + i] = out[:, lo:hi, hms:W - hms].mean((1, 2), dtype=np.float64)
        return res

    def write_slab(out, z0, marker):
        """one write per block (the last ones padded)"""
        tw = time.time()
        nz = out.shape[1]
        si = (z0 - R0) // a.nz

        def put(j):
            blk = out[j * BA:(j + 1) * BA]
            if blk.shape != (BA, a.nz, W):
                pad = np.zeros((BA, a.nz, W), np.float32)
                pad[:blk.shape[0], :nz] = blk
                blk = pad
            fo.pwrite(base + (j * NS + si) * cb, blk.reshape(-1).view(np.uint8))
        list(wpool.map(put, range(NJ)))
        if a.stats:
            fo.pwrite(stats_off + si * 5 * NTG * 4, band_means(out, z0).reshape(-1).view(np.uint8))
        fo.fsync()
        open(marker, "w").close()
        return time.time() - tw

    def read_rows(fr_rows, fr, rnd):
        """my slab's raw rows (frames fr): each rank reads all rows of the round for a
        share of the frames, then Alltoallv hands every rank its own rows"""
        n = len(rnd)
        z_hi = [min(z + a.nz, R1) for z in rnd]
        nrow = [z1 - z0 for z0, z1 in zip(rnd, z_hi)] + [0] * (size - n)
        q0 = H - z_hi[-1]                          # first raw row of the round (flipped)
        me = nrow[rank]
        res = np.empty((len(fr), me, W), fr_rows.dtype)
        rowt = MPI.BYTE.Create_contiguous(W * fr_rows.dtype.itemsize).Commit()
        order = list(range(n))[::-1]               # in raw rows the last slab comes first
        FB = 4096                                  # frames per exchange batch
        for b0 in range(0, len(fr), FB):
            bf = fr[b0:b0 + FB]
            cut = [len(bf) * p // size for p in range(size + 1)]
            mf = bf[cut[rank]:cut[rank + 1]]       # my share of the batch
            scnt = [len(mf) * nrow[p] for p in range(size)]
            sdsp = np.concatenate([[0], np.cumsum(scnt)[:-1]]).astype(int).tolist()
            sbuf = np.empty((sum(scnt), W), fr_rows.dtype)
            send = [sbuf[sdsp[p]:sdsp[p] + scnt[p]].reshape(len(mf), nrow[p], W) for p in range(size)]

            def one(q):                            # one read per frame, split over the slabs
                o = fr_rows.off[mf[q]] + q0 * fr_rows.row
                iov = [memoryview(send[p][q]).cast("B") for p in order if send[p][q].size]
                got = os.preadv(fr_rows.raw.fd, iov, o)
                for v in iov:                      # short read: finish the rest
                    if got < len(v):
                        fr_rows.raw.read_into(o + max(got, 0), v[max(got, 0):])
                    got -= len(v)
                    o += len(v)
            list(pool.map(one, range(len(mf)), chunksize=16))
            rcnt = [(cut[p + 1] - cut[p]) * me for p in range(size)]
            rdsp = np.concatenate([[0], np.cumsum(rcnt)[:-1]]).astype(int).tolist()
            rbuf = res[b0:b0 + len(bf)]
            comm.Alltoallv([sbuf, (scnt, sdsp), rowt], [rbuf, (rcnt, rdsp), rowt])
            del send, sbuf
        rowt.Free()
        return res

    t_start = time.time()
    t_read = t_comp = t_write = 0.0
    pending = None
    n_done = 0
    try:
        for rnd in rounds:
            z0 = rnd[rank] if rank < len(rnd) else None
            todo = z0 is not None and not os.path.exists(f"{done_dir}/{z0:06d}")
            if not comm.allreduce(int(todo)):
                if z0 is not None:
                    n_done += 1
                continue
            t = time.time()          # all ranks read, also those without a slab left
            raw = [read_rows(r, list(fr), rnd) if len(fr) else None for r, fr in zip(raws, seg_frames)]
            if z0 is None:
                t_read += time.time() - t
                continue
            n_done += 1
            z1 = min(z0 + a.nz, R1)
            nz = z1 - z0
            marker = f"{done_dir}/{z0:06d}"
            q0, q1 = H - z1, H - z0            # output rows z0..z1 = raw rows H-z1..H-z0, flipped
            dk_h = darkr.read(q0, q1)
            fw_h = [wr.read(q0, q1) for wr in whiters]
            t_read += time.time() - t
            if not todo:                       # done before (resume)
                continue

            t = time.time()
            out = np.empty((NTG, nz, W), np.float32)
            for g0 in range(0, nz, a.nz_gpu):
                g1 = min(g0 + a.nz_gpu, nz)
                for attempt in range(10):
                    try:
                        sl = slice(g0, g1)
                        dk = dezinger(cp.asarray(dk_h[:, sl], cp.float32), a.dezinger, thr).mean(0)
                        FS = cp.stack([dezinger(cp.asarray(fh[:, sl], cp.float32), a.dezinger, thr).mean(0)
                                       * cp.float32(1 + 1e-5) - dk for fh in fw_h])
                        P = cp.empty((len(used), g1 - g0, W), cp.float32)
                        p0 = 0
                        for si in range(len(segs)):
                            if raw[si] is None:
                                continue
                            d = dezinger(cp.asarray(raw[si][:, sl], cp.float32), a.dezinger, thr)
                            n_ = d.shape[0]
                            vv = cp.asarray(v_used[p0:p0 + n_])[:, None, None]
                            ka = cp.asarray(k0p[p0:p0 + n_]); kb = cp.asarray(k1p[p0:p0 + n_])
                            for b0 in range(0, n_, 4096):
                                b1 = min(b0 + 4096, n_)
                                fa = FS[ka[b0:b1]]
                                fl = fa + vv[b0:b1] * (FS[kb[b0:b1]] - fa)
                                del fa
                                P[p0 + b0:p0 + b1] = (d[b0:b1] - dk) / fl
                                del fl
                            p0 += n_
                            del d, vv
                        o = P[L_d]                     # resample onto the grid
                        o += w_d * (P[R_d] - o)
                        del P
                        if a.fw_level > 0:             # ring removal (0 = off)
                            o = remove_stripe.remove_stripe_fw(o, a.fw_sigma, "sym16", a.fw_level)
                        out[:, nz - g1:nz - g0] = (o[:, ::-1] if a.no_hflip else o[:, ::-1, ::-1]).get()   # flip rows, columns
                        del o
                        cp.get_default_memory_pool().free_all_blocks()
                        break
                    except cp.cuda.memory.OutOfMemoryError as e:
                        cp.get_default_memory_pool().free_all_blocks()
                        log(f"  [rank {rank}] GPU OOM rows [{z0 + g0},{z0 + g1}) attempt "
                            f"{attempt + 1}/10: {e}; retry in 60 s")
                        time.sleep(60)
                else:
                    raise RuntimeError("GPU memory unavailable")
            t_comp += time.time() - t

            if a.sync_write:
                del raw
                t_write += write_slab(out, z0, marker)
            else:
                if pending is not None:
                    t_write += pending.result()
                pending = writer.submit(write_slab, out, z0, marker)
            log(f"  [rank {rank}] slab {n_done}/{len(mine)} rows [{z0},{z1}) "
                f"read={t_read:.0f}s comp={t_comp:.0f}s write={t_write:.0f}s "
                f"elapsed={time.time() - t_start:.0f}s")
            raw = out = None
        if pending is not None:
            t_write += pending.result()
    finally:
        writer.shutdown(wait=True)
        wpool.shutdown()
        fo.close()
        for r in raws + [darkr] + whiters:
            r.close()
        pool.shutdown()
    log(f"  [rank {rank}] finished after {time.time() - t_start:.0f}s")
