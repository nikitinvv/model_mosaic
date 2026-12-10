"""Frame checks for raw files without camera frame stamps (used by combine_tile.py):
per-frame mean of a few rows and the normalised change to the next frame
(a dropped frame is a jump of about twice the usual change, a duplicate zero)."""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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

