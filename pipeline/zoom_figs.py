"""x-y slice figure: overview + two 10x and five 50x zooms.

    python zoom_figs.py REC.h5 LABEL OUT.png SLICE [--px PIXEL_mm]

Zoom centres are offsets from the slice centre (set on the marmoset s4 slices);
regions outside the slice are skipped."""
import argparse

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.ndimage import uniform_filter  # noqa: E402

R10 = {"P": (2991, -1009), "Q": (8991, 12991)}
R50 = {"A": (410, -590), "B": (12410, -10590), "C": (7410, 14410), "D": (-7090, -1090), "E": (11910, -15990)}
C10 = ["gold", "deepskyblue"]
C50 = ["tab:red", "tab:orange", "tab:green", "tab:purple", "tab:pink"]


def binned(a, b):
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))


def scalebar(ax, x0, x1, y0, y1, mm, label, fs, px):
    L = mm / px
    bx, by = x0 + 0.08 * (x1 - x0), y0 + 0.92 * (y1 - y0)
    ax.plot([bx, bx + L], [by, by], color="white", lw=3, solid_capstyle="butt",
            path_effects=[pe.SimpleLineShadow(offset=(1.2, -1.2), shadow_color="black", alpha=0.7), pe.Normal()])
    ax.text(bx, by - 0.03 * (y1 - y0), label, color="white", ha="left", va="bottom", fontsize=fs, weight="bold",
            path_effects=[pe.SimplePatchShadow(offset=(1.2, -1.2), shadow_rgbFace="black", alpha=0.7), pe.Normal()])


def boxed(a, c):
    a.set_xticks([])
    a.set_yticks([])
    for sp in a.spines.values():
        sp.set_color(c)
        sp.set_linewidth(2)


def colorbar(fig, v):
    """vertical colorbar at the right edge for the fixed grey range v"""
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(*v), cmap="gray")
    cb = fig.colorbar(sm, cax=fig.add_axes([0.962, 0.1, 0.01, 0.8]))
    cb.ax.tick_params(labelsize=8)
    cb.formatter.set_powerlimits((0, 0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rec")
    p.add_argument("label")
    p.add_argument("out")
    p.add_argument("slice", type=int)
    p.add_argument("--px", type=float, default=0.4596e-3, help="pixel, mm")
    p.add_argument("--vrange", type=float, nargs=2, default=None, help="fixed grey range + colorbar")
    a = p.parse_args()
    px = a.px
    s = h5py.File(a.rec, "r")["exchange/data"][a.slice].astype(np.float32)
    N = s.shape[0]
    c0, hw = N // 2, min(12000, N // 2)
    st = max(1, hw // 750)
    v = np.percentile(s[c0 - hw:c0 + hw:st, c0 - hw:c0 + hw:st], [1, 99.5])
    ob = max(1, N // 1700)
    ov = binned(s, ob)
    n_ = ov.shape[0]
    yy, xx = np.indices(ov.shape)
    inner = np.hypot(yy - n_ / 2, xx - n_ / 2) < 0.42 * n_
    loc = np.sqrt(np.maximum(uniform_filter(ov ** 2, 5) - uniform_filter(ov, 5) ** 2, 0))
    tis = inner & (loc > np.percentile(loc[inner], 60))
    vo = np.percentile(ov[tis], [1, 99]) if tis.any() and np.ptp(ov[tis]) > 0 else v
    if a.vrange:
        v = vo = a.vrange
    W10, W50 = N // 10, N // 50

    fig = plt.figure(figsize=(13.333, 7.5))
    top = fig.add_gridspec(1, 3, left=0.06, right=0.95, top=0.95, bottom=0.385, wspace=0.06)
    bot = fig.add_gridspec(1, 5, left=0.06, right=0.95, top=0.33, bottom=0.01, wspace=0.04)
    ax0 = fig.add_subplot(top[0, 0])
    ax0.imshow(ov, cmap="gray", vmin=vo[0], vmax=vo[1], extent=(0, N, N, 0))
    ax0.set_title(f"{a.label}: {N:,} x {N:,} px ({px * 1e3:.4g} um)", fontsize=11)
    scalebar(ax0, 0, N, 0, N, 5, "5 mm", 11, px)

    def inside(x, y, w):
        return 0 <= x and 0 <= y and x + w <= N and y + w <= N

    boxes50 = []
    for i, ((nm, (dx, dy)), c) in enumerate(zip(R50.items(), C50)):
        x0, y0 = c0 + dx - W50 // 2, c0 + dy - W50 // 2
        if not inside(x0, y0, W50):
            continue
        boxes50.append((nm, x0, y0, c))
        ax0.add_patch(Rectangle((x0, y0), W50, W50, fill=False, ec=c, lw=1.5))
        ax0.text(x0 + W50 + 300, y0, nm, color=c, fontsize=11, weight="bold", va="top")
        ax = fig.add_subplot(bot[0, i])
        ax.imshow(s[y0:y0 + W50, x0:x0 + W50], cmap="gray", vmin=v[0], vmax=v[1], extent=(x0, x0 + W50, y0 + W50, y0))
        scalebar(ax, x0, x0 + W50, y0, y0 + W50, 0.05, "50 um", 9, px)
        ax.set_title(f"{nm}: 50x ({W50 * px * 1e3:.0f} um)", fontsize=10, color=c, pad=2)
        boxed(ax, c)
    for i, ((nm, (dx, dy)), c) in enumerate(zip(R10.items(), C10)):
        x0, y0 = c0 + dx - W10 // 2, c0 + dy - W10 // 2
        if not inside(x0, y0, W10):
            continue
        ax0.add_patch(Rectangle((x0, y0), W10, W10, fill=False, ec=c, lw=1.8, ls="--"))
        ax0.text(x0, y0 - 400, nm, color=c, fontsize=12, weight="bold")
        ax = fig.add_subplot(top[0, 1 + i])
        ax.imshow(binned(s[y0:y0 + W10, x0:x0 + W10], max(1, W10 // 1376)), cmap="gray", vmin=v[0], vmax=v[1],
                  extent=(x0, x0 + W10, y0 + W10, y0))
        for nm5, x5, y5, c5 in boxes50:          # 50x areas inside this 10x panel
            if x0 <= x5 and x5 + W50 <= x0 + W10 and y0 <= y5 and y5 + W50 <= y0 + W10:
                ax.add_patch(Rectangle((x5, y5), W50, W50, fill=False, ec=c5, lw=1.5))
                ax.text(x5 + W50 + 60, y5, nm5, color=c5, fontsize=10, weight="bold", va="top")
        scalebar(ax, x0, x0 + W10, y0, y0 + W10, 0.5, "0.5 mm", 10, px)
        ax.set_title(f"{nm}: 10x ({W10 * px:.2f} mm)", fontsize=11, color=c, pad=2)
        boxed(ax, c)
    if a.vrange:
        colorbar(fig, a.vrange)
    plt.savefig(a.out, dpi=400)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()
