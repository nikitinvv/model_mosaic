#!/usr/bin/env python
"""Quick per-frame check of a tomoscan h5 file from a few detector rows.

For every projection: mean intensity of the sampled rows (beam loss = very low
values) and the change to the next frame after normalising each frame by its
mean (so beam dips do not count).  A dropped frame shows as a jump of about
twice the usual change; a duplicated frame as zero change.

    python scan_check.py FILE.h5 [FILE2.h5 ...] [--plot out.png]
Used by combine_tile.py to place missing frames in files without camera
frame stamps.
"""
import argparse
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

sys.path.insert(0, "/home/beams2/VNIKITIN/mosaic_modeling/modeling")
import gio_h5  # noqa: E402


def profile(fn, nrows=8, bin_=8, pool=None):
    """per-frame mean intensity and normalised frame-to-frame change."""
    own = pool is None
    pool = pool or ThreadPoolExecutor(32)
    r = gio_h5.FrameRows(fn, "exchange/data", pool)
    H, W = r.H, r.W
    rows = np.linspace(H * 0.15, H * 0.85, nrows).astype(int)
    blocks = [r.read(z, z + 1).astype(np.float32)[:, 0] for z in rows]   # (NT, W) each
    r.close()
    if own:
        pool.shutdown()
    x = np.stack(blocks, 1)                                  # (NT, nrows, W)
    x = x[:, :, :W // bin_ * bin_].reshape(len(x), nrows, -1, bin_).mean(3)
    mean = x.mean((1, 2))
    n = x / mean[:, None, None]
    change = np.abs(np.diff(n, axis=0)).mean((1, 2))
    same = np.all(np.diff(x, axis=0) == 0, axis=(1, 2))
    return mean, change, same


def missing_positions(change, n_missing, min_ratio=1.5, win=50):
    """indices i (gap between frame i and i+1) of the n_missing largest jumps
    relative to the local median change; -1 = at the end (no clear jump)."""
    from scipy.ndimage import median_filter
    ratio = change / np.maximum(median_filter(change, win, mode="nearest"), 1e-12)
    out = []
    r = ratio.copy()
    for _ in range(n_missing):
        i = int(np.argmax(r))
        if r[i] < min_ratio:
            out.append(-1)
        else:
            out.append(i)
            r[max(i - 2, 0):i + 3] = 0
    return out, ratio


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("files", nargs="+")
    p.add_argument("--beam-low", type=float, default=0.5,
                   help="flag frames whose mean is below this fraction of the median")
    p.add_argument("--plot", default=None)
    a = p.parse_args()
    res = []
    for fn in a.files:
        mean, change, same = profile(fn)
        with h5py.File(fn, "r") as f:
            na = int(f["process/acquisition/rotation/num_angles"][()]) \
                if "process/acquisition/rotation/num_angles" in f else len(mean)
        low = np.flatnonzero(mean < a.beam_low * np.median(mean))
        miss, ratio = missing_positions(change, max(na - len(mean), 0))
        top = np.argsort(ratio)[::-1][:5]
        print(f"{os.path.basename(fn)}: {len(mean)} frames (expected {na}); "
              f"beam-low frames {len(low)}{' ' + str(low[:20].tolist()) if len(low) else ''}; "
              f"duplicates {int(same.sum())}{' ' + str(np.flatnonzero(same)[:10].tolist()) if same.any() else ''}; "
              f"missing-frame gaps after {miss}; largest jumps "
              + ", ".join(f"{i}:{ratio[i]:.2f}" for i in top), flush=True)
        res.append((fn, mean, ratio))
    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(len(res), 2, figsize=(16, 3 * len(res)), squeeze=False)
        for k, (fn, mean, ratio) in enumerate(res):
            ax[k, 0].plot(mean, lw=0.5)
            ax[k, 0].set_title(f"{os.path.basename(fn)}: mean intensity")
            ax[k, 1].plot(ratio, lw=0.5)
            ax[k, 1].set_title("frame change / local median")
        plt.tight_layout()
        plt.savefig(a.plot, dpi=60)


if __name__ == "__main__":
    main()
