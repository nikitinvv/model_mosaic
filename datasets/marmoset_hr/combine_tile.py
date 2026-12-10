#!/usr/bin/env python
"""One 19-BM mosaic tile scanned in several segments -> one corrected dataset
on a uniform 0..360 deg angle grid.

A tile (e.g. marmoset_s2_L5_r1) is a set of files {name}_NNNN.h5, each one
segment of the rotation, possibly with different angular steps (fine 0.0058
deg, coarse 0.0696 = 12 x fine, short fill-ins around 178-180 / 358-360 deg).
Files without exchange/data (aborted scans) are skipped.

Angles: tomoscan's exchange/theta is nominal (start + i * step), it ignores
frames the camera dropped.  The camera frame stamps (defaults/CameraFrameStamp,
one per PSO pulse, restarting at 0 for each dark/flat/data block) give the
real pulse number, so frame i is at theta[0] + stamp_i * step.  A repeated
stamp is the same frame stored twice: the repeat is dropped.  A skipped stamp
is a missing frame: it is filled by the linear interpolation below.

Grid: theta_k = k * D and 180 + k * D for k * D < 180, D = the step of the
longest segment (or --dtheta), so the fine segments' frames sit on the grid
and theta / theta+180 pairs are exact.  For every grid angle the two measured
frames around it (from all segments, sorted by angle) are blended linearly;
where segments overlap, the one with the finer step is used.  Coarse frames
fill the fine grid this way, and so do missing frames.  360 deg wraps to 0.

Per frame (each detector row slab, all angles at once):
  1. flip       vertical and horizontal (raw row H-1-z, column W-1-x)
  2. dezinger   median [w, 1, w] (angles, -, columns) per segment, replace
                where value - median > threshold; also darks and flats
  3. dark-flat  (data - dark) / (flat - dark), flat = (1-v) F0 + v F1,
                F0 = the tile's flats (first segment holding data_white),
                F1 = --flat-end file's flats, v = linear in acquisition time
                between the two flat sets (camera timestamps + start_date)
  4. combine    resample all segments onto the grid (linear in angle)
  5. fw         tomocupy remove_stripe_fw on the gridded sinograms

Output: exchange/data (NTG, H, W) float32 transmission (no -log, no Paganin),
contiguous; exchange/theta (deg); data_dark = 0, data_white = 1 (one frame
each) so tomocupy can read it as is.  process/grid/{left,right,w} = the
frames each grid angle was made from.

Roles (one process per GPU; --rank/--size, or OMPI_COMM_WORLD_* from mpirun):
  --plan    print segments, grid and interpolation statistics only
  --init    create OUT.part (all space allocated) and the marker dir
  --worker  rank r of s takes row slabs r, r+s, ...; a marker per slab
  --finish  check markers, rename OUT.part -> OUT
"""
import argparse
import glob
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import h5py
import numpy as np

MM = "/home/beams2/VNIKITIN/mosaic_modeling/modeling"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [MM, HERE]
import gio_h5  # noqa: E402  local files, or through gio's I/O servers (tomo4)


def log(*a):
    print(*a, flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data")
    p.add_argument("--name", required=True, help="tile, e.g. marmoset_s2_L5_r1")
    p.add_argument("--segments", type=int, nargs="+", default=None,
                   help="file numbers to use (default: all {name}_NNNN.h5 with data)")
    p.add_argument("--flat-end", default=None,
                   help="h5 file whose data_white is the closing flat set "
                        "(e.g. the next level's first scan); none = F0 only")
    p.add_argument("--flat-pool", nargs="+", default=None,
                   help="h5 files (globs allowed) whose data_white form a pool of flat "
                        "sets; sorted by acquisition time, each projection uses the two "
                        "sets just before and after it (linear in time; nearest set "
                        "outside the pool's time span).  Overrides --flat-end/--flat-from")
    p.add_argument("--flat-from", default=None,
                   help="h5 file with the start flats if the tile has none")
    p.add_argument("--dark-from", default=None,
                   help="h5 file with the darks if the tile has none")
    p.add_argument("--out", required=True, help="output .h5")
    p.add_argument("--dtheta", type=float, default=None,
                   help="grid step, deg (default: step of the longest segment)")
    p.add_argument("--angle-step", type=int, default=1,
                   help="keep every k-th grid angle in each half (theta/theta+180 pairs stay exact); "
                        "only the frames those angles need are read")
    p.add_argument("--rows", type=int, nargs=2, default=None,
                   help="output rows [R0, R1) only (tests)")
    p.add_argument("--nz", type=int, default=32, help="output rows per slab")
    p.add_argument("--nz-gpu", type=int, default=4, help="rows per GPU pass")
    p.add_argument("--dezinger", type=int, default=5)
    p.add_argument("--dezinger-threshold", type=float, default=5000)
    p.add_argument("--stripe", choices=("fw", "vo-all", "none"), default="fw",
                   help="ring removal on the gridded sinograms: tomocupy "
                        "remove_stripe_fw, or remove_all_stripe (Vo)")
    p.add_argument("--vo-snr", type=float, default=3)
    p.add_argument("--vo-la", type=int, default=61)
    p.add_argument("--vo-sm", type=int, default=21)
    p.add_argument("--fw-sigma", type=float, default=1.0)
    p.add_argument("--fw-filter", default="sym16")
    p.add_argument("--fw-level", type=int, default=7)
    p.add_argument("--fw-window", type=float, default=0,
                   help="deg: fw on overlapping angle windows of this width "
                        "(half-overlap, sin^2 tapers summing to 1, wrapping "
                        "360 -> 0) so stripes that drift during the scan are "
                        "removed per window; 0 = one fw over all angles")
    p.add_argument("--fw-two-pass", action="store_true",
                   help="with --fw-window: first one fw over all angles (fixed "
                        "narrow stripes), then the windowed fw (drifting ones)")
    p.add_argument("--io-threads", type=int, default=16)
    p.add_argument("--min-free-tb", type=float, default=2.0)
    p.add_argument("--marker-dir", default=None,
                   help="slab markers (default OUT.done); under gio it must be "
                        "visible to every rank, i.e. not on /gdata")
    p.add_argument("--rank", type=int, default=None)
    p.add_argument("--size", type=int, default=None)
    role = p.add_mutually_exclusive_group(required=True)
    role.add_argument("--plan", action="store_true")
    role.add_argument("--init", action="store_true")
    role.add_argument("--worker", action="store_true")
    role.add_argument("--finish", action="store_true")
    return p.parse_args()


def epoch(v):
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
            step = float(f["process/acquisition/rotation/step"][()])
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
            na = int(f["process/acquisition/rotation/num_angles"][()]) \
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
    """pulse number per stored frame (-1 = repeated frame, dropped) for files
    without camera stamps, from scan_check.profile: a frame equal to the one
    before is a repeat; tomoscan's pattern is a dropped frame right before a
    repeat, so each repeat gets one gap just before it; any further missing
    frames (na - frames kept) go to the largest jumps in the normalised
    frame-to-frame change (else to the end)."""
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


def flat_end_info(fn, need="exchange/data_white"):
    """darks/flats of another file (other tile or level): count and time."""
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


def remote_setup(args):
    """setup() on a gio I/O server (sees /gdata); args = vars(namespace)."""
    a = argparse.Namespace(**args)
    return setup(a)


def setup(a):
    # names: {tile}_NNNN.h5, or {tile}_sK_NNNN.h5 (segment number K, scan number NNNN)
    pat = f"{a.raw_dir}/{a.name}_[0-9][0-9][0-9][0-9].h5"
    files = sorted(glob.glob(pat) + glob.glob(f"{a.raw_dir}/{a.name}_s[0-9]*_[0-9][0-9][0-9][0-9].h5"))
    if a.segments:                     # by scan number NNNN, in either naming
        files = []
        for n in a.segments:
            m = sorted(glob.glob(f"{a.raw_dir}/{a.name}_{n:04d}.h5")
                       + glob.glob(f"{a.raw_dir}/{a.name}_s[0-9]*_{n:04d}.h5"))
            if not m:
                raise SystemExit(f"--segments: no file for scan {n:04d} of {a.name}")
            files += m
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
    ref = next((s for s in segs if s["nw"]), None)
    dref = next((s for s in segs if s["nd"]), None)
    if a.flat_from:
        ref = flat_end_info(a.flat_from)
    if a.dark_from:
        dref = flat_end_info(a.dark_from, "exchange/data_dark")
    if ref is None or dref is None:
        msg = (f"{a.name}: no {'flats' if ref is None else ''}"
               f"{' and no ' if ref is None and dref is None else ''}"
               f"{'darks' if dref is None else ''} in its segments; give "
               f"--flat-from / --dark-from")
        if not a.plan:
            raise SystemExit(msg)
        log("  " + msg)
        ref = ref or dict(file="NONE", nw=0, t_white=segs[0]["t_start"])
        dref = dref or dict(file="NONE", nd=0)
    fe = flat_end_info(a.flat_end) if a.flat_end else None
    if fe and fe["t_white"] < ref["t_white"]:
        # the other flat set was taken before the tile's own (a segment rescanned
        # later): F0 must be the earlier set so v (clipped to 0..1) follows time
        ref, fe = fe, ref
    g = build_grid(segs, a.dtheta)
    if getattr(a, "angle_step", 1) > 1:
        half = len(g["grid"]) // 2
        k = np.arange(0, half, a.angle_step)
        sel = np.concatenate([k, half + k])
        for key in ("grid", "left", "right", "w", "gap"):
            g[key] = g[key][sel]
    # flat sets, sorted by acquisition time
    if a.flat_pool:
        names = sorted({f for pat in a.flat_pool for f in (glob.glob(pat) or [pat])})
        fsets = []
        for fn in names:
            try:
                with h5py.File(fn, "r") as f:
                    if "exchange/data_white" not in f or f["exchange/data_white"].shape[0] == 0:
                        continue
            except OSError:
                continue
            try:
                fsets.append(flat_end_info(fn))
            except (KeyError, OSError, ValueError) as e:   # e.g. a scan still being written
                log(f"  flat pool: skip {os.path.basename(fn)} ({e.__class__.__name__})")
        if not fsets:
            raise SystemExit("--flat-pool: no file with data_white")
    else:
        fsets = [ref] + ([fe] if fe else [])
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
    return segs, H, W, ref, dref, fe, g, v.astype(np.float32)


def report(a, segs, H, W, ref, dref, fe, g, v):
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
    nb = len(gr) * H * W * 4
    log(f"  output ({len(gr)}, {H if not a.rows else a.rows[1] - a.rows[0]}, "
        f"{W}) float32 = {nb / 1e12:.2f} TB (full height) -> {a.out}")


def dezinger(x, w, thr):
    """tomocupy remove_outliers on an (n, rows, cols) stack, in place."""
    import cupy as cp
    from cupyx.scipy import ndimage
    if w > 0:
        f = ndimage.median_filter(x, (w, 1, w))
        x[:] = cp.where((x > f) & (x - f > thr), f, x)
        del f
    return x


def main():
    a = parse()
    if gio_h5.REMOTE:
        # files only visible to the I/O servers: segment / angle analysis there
        segs, H, W, ref, dref, fe, g, v = gio_h5._gio.call(
            "marmoset_hr.combine_tile:remote_setup", vars(a))
    else:
        segs, H, W, ref, dref, fe, g, v = setup(a)
    report(a, segs, H, W, ref, dref, fe, g, v)
    if a.plan:
        return
    NTG = len(g["grid"])
    R0, R1 = a.rows if a.rows else (0, H)
    NR = R1 - R0
    part, done_dir = a.out + ".part", (a.marker_dir or a.out + ".done")
    slabs = list(range(R0, R1, a.nz))
    nbytes = NTG * NR * W * 4

    # ------------------------------------------------------------- init
    if a.init:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        if os.path.exists(part):
            with h5py.File(part, "r") as f:
                if f["exchange/data"].shape != (NTG, NR, W):
                    raise SystemExit(f"{part}: shape differs; delete it")
            log(f"  {part} exists: keeping it and its markers (resume)")
            os.makedirs(done_dir, exist_ok=True)
            return
        if os.path.exists(a.out):
            raise SystemExit(f"{a.out} exists; delete it to redo")
        free = shutil.disk_usage(os.path.dirname(os.path.abspath(a.out))).free
        log(f"  free {free / 1e12:.1f} TB, need {nbytes / 1e12:.2f} TB")
        if free - nbytes < a.min_free_tb * 1e12:
            raise SystemExit("not enough free space")
        shutil.rmtree(done_dir, ignore_errors=True)
        with h5py.File(part, "w", alignment_threshold=1, alignment_interval=4096) as f:
            ex = f.create_group("exchange")
            dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            dcpl.set_layout(h5py.h5d.CONTIGUOUS)
            dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
            dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
            h5py.h5d.create(ex.id, b"data", h5py.h5t.IEEE_F32LE,
                            h5py.h5s.create_simple((NTG, NR, W)), dcpl=dcpl).close()
            ex.create_dataset("theta", data=g["grid"].astype(np.float32))
            ex.create_dataset("data_dark", data=np.zeros((1, NR, W), np.float32))
            ex.create_dataset("data_white", data=np.ones((1, NR, W), np.float32))
            pg = f.create_group("process/grid")
            for k in ("left", "right", "w"):
                pg.create_dataset(k, data=g[k])
            pg.create_dataset("frame_offsets", data=g["offs"])
            pg.create_dataset("flat_v", data=v)
            d = ex["data"]
            for k, val in dict(
                    tile=a.name,
                    segments=" ".join(os.path.basename(s["file"]) for s in segs),
                    dtheta=g["dtheta"], rows=(R0, R1),
                    darks=os.path.basename(dref["file"]),
                    flats=" ".join(os.path.basename(x["file"]) for x in g["flat_sets"]),
                    flat_interp="per projection, linear in time between the two flat sets "
                                "just before and after it (nearest outside their span)",
                    flip="vertical and horizontal",
                    dezinger=a.dezinger, dezinger_threshold=a.dezinger_threshold,
                    stripe=(f"vo-all snr={a.vo_snr} la={a.vo_la} sm={a.vo_sm}" if a.stripe == "vo-all" else
                            f"fw sigma={a.fw_sigma} {a.fw_filter} level={a.fw_level}"
                            + (f" in {a.fw_window} deg windows" if a.fw_window else "")
                            + (" after one over all angles" if a.fw_window and a.fw_two_pass else "")
                            if a.stripe == "fw" else "none"),
                    content="dark-flat corrected transmission (no -log), "
                            "flipped, dezinger, ring removal, all segments "
                            "resampled linearly onto the uniform grid").items():
                d.attrs[k] = val
        os.makedirs(done_dir, exist_ok=True)
        log(f"  init done: {part}")
        return

    # ----------------------------------------------------------- finish
    if a.finish:
        left_ = [z for z in slabs if not os.path.exists(f"{done_dir}/{z:06d}")]
        if left_:
            raise SystemExit(f"INCOMPLETE: {len(left_)} of {len(slabs)} slabs "
                             f"missing (first {left_[:5]})")
        os.rename(part, a.out)
        shutil.rmtree(done_dir, ignore_errors=True)
        log(f"DONE -> {a.out}")
        return

    # ----------------------------------------------------------- worker
    import cupy as cp
    sys.path.insert(0, "/home/beams2/VNIKITIN/tomocupy/src/tomocupy/processing")
    import remove_stripe                      # noqa: E402  tomocupy's fw

    if gio_h5.REMOTE:
        rank, size = gio_h5.rank_size()
    else:
        rank = a.rank if a.rank is not None else int(os.environ.get("OMPI_COMM_WORLD_RANK", 0))
        size = a.size if a.size is not None else int(os.environ.get("OMPI_COMM_WORLD_SIZE", 1))
    mine = slabs[rank::size]
    off0 = gio_h5._layout(part, ["exchange/data"])["exchange/data"]["offset"]
    if off0 is None:
        raise SystemExit(f"{part}: exchange/data not allocated")
    log(f"  [rank {rank}/{size}] {os.uname().nodename.split('.')[0]} "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} {len(mine)} slabs")

    # frames each segment must provide (global ids -> per-segment indices)
    offs = g["offs"]
    used = np.unique(np.concatenate([g["left"], g["right"]]))
    seg_frames = []                            # per segment: data indices read
    for si, s in enumerate(segs):
        u = used[(used >= offs[si]) & (used < offs[si + 1])] - offs[si]
        seg_frames.append(u)
    # position of each used global frame in the stacked normalized array
    pos = np.full(offs[-1], -1, np.int64)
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

    def fw_windowed(o, L, a):
        """sum over windows k of w_k * fw(o[window k]); windows of L angles
        every L/2, circular in angle, w = sin^2 taper (partition of unity)."""
        n = o.shape[0]
        L = int(round(L)) // 2 * 2
        hop = L // 2
        nwin = int(np.ceil(n / hop))
        hop = n / nwin                     # even spacing all the way round
        acc = cp.zeros_like(o)
        t = (cp.arange(L, dtype=cp.float32) + 0.5) / L
        wt = cp.sin(cp.pi * t) ** 2        # windows at hop = L/2 sum to 1
        for k in range(nwin):
            s0 = int(round(k * hop))
            idx = (cp.arange(L) + s0) % n
            blk = remove_stripe.remove_stripe_fw(o[idx], a.fw_sigma, a.fw_filter, a.fw_level)
            acc[idx] += blk * wt[:, None, None]
            del blk
        # exact normalisation (hop is not exactly L/2 after rounding)
        wsum = cp.zeros(n, cp.float32)
        for k in range(nwin):
            s0 = int(round(k * hop))
            wsum[(cp.arange(L) + s0) % n] += wt
        acc /= wsum[:, None, None]
        return acc
    row_b = W * 4

    def write_slab(out, z0, marker):
        tw = time.time()
        nz = out.shape[1]
        n = nz * row_b

        def put(k):
            o = off0 + (k * NR + (z0 - R0)) * row_b
            fo.pwrite(o, out[k].reshape(-1).view(np.uint8)[:n])

        list(wpool.map(put, range(NTG), chunksize=256))
        fo.fsync()
        open(marker, "w").close()
        return time.time() - tw

    t_start = time.time()
    t_read = t_comp = t_write = 0.0
    pending = None
    try:
        for n_done, z0 in enumerate(mine, 1):
            marker = f"{done_dir}/{z0:06d}"
            if os.path.exists(marker):
                continue
            z1 = min(z0 + a.nz, R1)
            nz = z1 - z0
            # output rows z0..z1 (flipped) = raw rows H-z1 .. H-z0, reversed
            q0, q1 = H - z1, H - z0
            t = time.time()
            raw = [r.read(q0, q1, list(fr)) if len(fr) else None
                   for r, fr in zip(raws, seg_frames)]
            dk_h = darkr.read(q0, q1)
            fw_h = [wr.read(q0, q1) for wr in whiters]
            t_read += time.time() - t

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
                        # resample onto the grid
                        o = P[L_d]
                        o += w_d * (P[R_d] - o)
                        del P
                        if a.stripe == "vo-all":
                            o = remove_stripe.remove_all_stripe(o, a.vo_snr, a.vo_la, a.vo_sm, 1)
                        elif a.stripe == "fw":
                            if a.fw_window > 0:
                                if a.fw_two_pass:
                                    o = remove_stripe.remove_stripe_fw(o, a.fw_sigma, a.fw_filter, a.fw_level)
                                o = fw_windowed(o, a.fw_window / g["dtheta"], a)
                            else:
                                o = remove_stripe.remove_stripe_fw(o, a.fw_sigma, a.fw_filter, a.fw_level)
                        # flip: rows (raw order was bottom-up) and columns
                        out[:, nz - g1:nz - g0] = o[:, ::-1, ::-1].get()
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

            if pending is not None:
                t_write += pending.result()
            pending = writer.submit(write_slab, out, z0, marker)
            log(f"  [rank {rank}] slab {n_done}/{len(mine)} rows [{z0},{z1}) "
                f"read={t_read:.0f}s comp={t_comp:.0f}s write={t_write:.0f}s "
                f"elapsed={time.time() - t_start:.0f}s")
            del raw, out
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


if __name__ == "__main__":
    main()
