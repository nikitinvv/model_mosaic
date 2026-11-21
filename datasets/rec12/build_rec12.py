#!/usr/bin/env python
"""rec12.h5 = big_sandstone_full (A) + big_sandstone_full2 (B), stitched in z.

Geometry (full-resolution registration, rec12/refine_fullres.py): B[z, y, x] ~
A[z + 21173, y - 2, x - 266] (rigid; a 1.5e-4 scale difference leaves <= 1.6 px
at the cylinder edge, not resampled).  rec12 frame: A at (0, 2, 266), B at
(21173, 0, 0), shape (40859, 20852, 21116).

Per output slice:
  - each source masked to its reconstruction circle (radius N/2 - MARGIN)
  - each source normalised per slice, v' = (v - m(z)) * s0 / s(z) + m0, with m, s
    the measured z-profile (rec12/zprofile.py, smoothed): no brighter/darker bands
  - z < Z_BL0: A;  z >= Z_BL1: B;  in between a linear blend (A -> B), away from
    both bad overlap edges; where only one source covers a pixel, that one
Runs under gio/run.py (CPU only): reads A, B and writes rec12 on /gdata.
  python gio/run.py rec12/build_rec12.py [--z0 Z --z1 Z]   (subset for tests)
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import gio
from mpi_utils import COMM, RANK, SIZE

AN = "/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis"
A_FN = f"{AN}/big_sandstone_full_082_103_stitched/rec.h5"
B_FN = f"{AN}/big_sandstone_full2_104_121_stitched/rec.h5"
OUT = f"{AN}/big_sandstone_rec12/rec12.h5"
PROF = "/data2/19BM/2026-11-Boyer-1026094_rec/rec12"
DZ = 21173
A_OFF, B_OFF = (0, 2, 266), (DZ, 0, 0)
Z_BL0, Z_BL1 = DZ + 400, DZ + 1400          # blend band (rec12 slices)
MARGIN = 8                                   # px inside the reconstruction circle
ROWS = 256                                   # rows per processing block (threads)


def profile(fn, nz):
    """smoothed per-slice mean/std for slices 0..nz-1, clamped outside the
    range where the sample fills the core (ends of the sample, holder)"""
    t = np.load(fn)
    z, m, s = t[:, 0], t[:, 1], t[:, 2]
    k = np.ones(5) / 5
    ms = np.convolve(np.pad(m, 2, mode="edge"), k, "valid")
    ss = np.convolve(np.pad(s, 2, mode="edge"), k, "valid")
    ok = (m > 0.9 * np.median(m)) & (s > 0.9 * np.median(s)) & (s < 1.1 * np.median(s))
    zz = np.arange(nz)
    return (np.interp(zz, z[ok], ms[ok]), np.interp(zz, z[ok], ss[ok]),
            float(np.median(m[ok])), float(np.median(s[ok])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--z0", type=int, default=0)
    p.add_argument("--z1", type=int, default=None)
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    t0 = time.time()
    hdr = None
    if RANK == 0:
        ha = gio.call("meta:h5_header", A_FN, extra=())
        hb = gio.call("meta:h5_header", B_FN, extra=())
        hdr = (ha["shape"], hb["shape"], gio.call("meta:chunk_offsets", A_FN),
               gio.call("meta:chunk_offsets", B_FN))
    (sa, sb, offa, offb) = COMM.bcast(hdr, root=0)
    NZA, NA = sa[0], sa[1]
    NZB, NB = sb[0], sb[1]
    NZ = max(NZA + A_OFF[0], NZB + B_OFF[0])
    NY = max(NA + A_OFF[1], NB + B_OFF[1])
    NX = max(NA + A_OFF[2], NB + B_OFF[2])
    z1 = min(a.z1 or NZ, NZ)
    prof = (profile(f"{PROF}/zprof_full.npy", NZA), profile(f"{PROF}/zprof_full2.npy", NZB)) \
        if RANK == 0 else None
    (mA, sA, m0a, s0a), (mB, sB, m0b, s0b) = COMM.bcast(prof, root=0)
    m0, s0 = 0.5 * (m0a + m0b), 0.5 * (s0a + s0b)        # common target level

    if RANK == 0:
        print(f"A {sa} at {A_OFF}, B {sb} at {B_OFF} -> rec12 ({NZ}, {NY}, {NX}) = "
              f"{NZ * NY * NX * 4 / 1e12:.1f} TB; blend [{Z_BL0},{Z_BL1}); target mean "
              f"{m0:.4e} std {s0:.4e}; slices [{a.z0},{z1}), {SIZE} ranks", flush=True)
        offs = gio.call("meta:create_h5", a.out, (NZ, NY, NX), "<f4", (1, NY, NX),
                        attrs=dict(source_full=A_FN, source_full2=B_FN,
                                   full_offset_zyx=A_OFF, full2_offset_zyx=B_OFF,
                                   blend=(Z_BL0, Z_BL1), norm_target=(m0, s0),
                                   axes="z:y:x", description="ReconData (full + full2)"))
        offo = np.array([offs[(z, 0, 0)] for z in range(NZ)], np.int64)
    else:
        offo = None
    offo = COMM.bcast(offo, root=0)
    fa, fb = gio.RemoteFile(A_FN), gio.RemoteFile(B_FN)
    fo = gio.RemoteFile(a.out, write=True)

    yy = np.arange(max(NA, NB), dtype=np.float32)[:, None]
    xx = np.arange(max(NA, NB), dtype=np.float32)[None, :]

    def circle(n):
        c = (n - 1) / 2
        return (yy[:n] - c) ** 2 + (xx[:, :n] - c) ** 2 < (n / 2 - MARGIN) ** 2

    cA, cB = circle(NA), circle(NB)
    bufA = np.empty((NA, NA), np.float32)
    bufB = np.empty((NB, NB), np.float32)
    out = np.empty((NY, NX), np.float32)
    wsum = np.empty((NY, NX), np.float32)
    pool = ThreadPoolExecutor(4)
    cpool = ThreadPoolExecutor(int(__import__('os').environ.get('REC12_THREADS', 6)))
    mine = list(range(a.z0 + RANK, z1, SIZE))
    tr = tc = tw = 0.0
    pend = None
    for k, z in enumerate(mine):
        za, zb = z - A_OFF[0], z - B_OFF[0]
        useA = 0 <= za < NZA and z < Z_BL1
        useB = 0 <= zb < NZB and z >= Z_BL0
        if useA and useB:
            w = (z - Z_BL0) / (Z_BL1 - Z_BL0)
            wa, wb = 1 - w, w
        else:
            wa, wb = float(useA), float(useB)
        t = time.time()
        if pend is not None:                       # out/wsum are about to be reused
            pend.result()
        fut = []
        if useA:
            fut += fa.pread_async(offa[(za, 0, 0)], bufA)
        if useB:
            fut += fb.pread_async(offb[(zb, 0, 0)], bufB)
        for f_ in fut:
            f_.result()
        tr += time.time() - t
        t = time.time()
        srcs = []
        if useA and wa > 0:
            srcs.append((bufA, cA, A_OFF, mA[za], s0 / sA[za], wa))
        if useB and wb > 0:
            srcs.append((bufB, cB, B_OFF, mB[zb], s0 / sB[zb], wb))

        def block(r0):
            r1 = min(r0 + ROWS, NY)
            o, ws = out[r0:r1], wsum[r0:r1]
            o.fill(0)
            ws.fill(0)
            for buf, circ, off, mz, g, wt in srcs:
                n = buf.shape[0]
                a0, a1 = max(r0 - off[1], 0), min(r1 - off[1], n)   # source rows
                if a1 <= a0:
                    continue
                oo = o[a0 + off[1] - r0:a1 + off[1] - r0, off[2]:off[2] + n]
                ww = ws[a0 + off[1] - r0:a1 + off[1] - r0, off[2]:off[2] + n]
                cm = circ[a0:a1]
                v = buf[a0:a1] - np.float32(mz)
                v *= np.float32(g * wt)
                v += np.float32(m0 * wt)
                v *= cm
                oo += v
                ww += cm * np.float32(wt)
            np.divide(o, ws, out=o, where=ws > 0)
            o[ws == 0] = 0

        list(cpool.map(block, range(0, NY, ROWS)))
        tc += time.time() - t
        t_w = time.time()
        pend = pool.submit(fo.pwrite, offo[z], out)
        tw += time.time() - t_w
        if k % 50 == 0 or k == len(mine) - 1:
            print(f"  [rank {RANK}] slice {z} ({k + 1}/{len(mine)})  read={tr:.0f}s "
                  f"compute={tc:.0f}s  elapsed={time.time() - t0:.0f}s", flush=True)
    if pend is not None:
        pend.result()
    COMM.Barrier()
    if RANK == 0:
        fo.fsync()
        print(f"wrote rec12 slices [{a.z0},{z1}) to {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
