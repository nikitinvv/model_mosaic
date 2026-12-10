#!/usr/bin/env python
"""Orthogonal-cut figures of rec.h5 (x-y slice + the x-z / y-z cuts saved by the FBP),
level overlaps marked, plus zooms of the cuts.

    python ortho_figs.py REC.h5 OUT_PREFIX "LABEL" --seam 2095 2368 [...] [--px 0.4596e-3]
"""
import argparse
import glob
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle
from scipy.ndimage import uniform_filter


def binned(a, b):
    h, w = a.shape[0] // b * b, a.shape[1] // b * b
    return a[:h, :w].reshape(h // b, b, w // b, b).mean((1, 3))


def scalebar(ax, x0, x1, y0, y1, px, mm, label, fs):
    L = mm / px
    if L > 0.6 * (x1 - x0):          # does not fit this panel
        return
    bx, by = x0 + 0.05 * (x1 - x0), y0 + 0.9 * (y1 - y0)
    ax.plot([bx, bx + L], [by, by], color="white", lw=3, solid_capstyle="butt",
            path_effects=[pe.SimpleLineShadow(offset=(1.2, -1.2), shadow_color="black", alpha=0.7),
                          pe.Normal()])
    ax.text(bx, by - 0.04 * (y1 - y0), label, color="white", ha="left", va="bottom",
            fontsize=fs, weight="bold",
            path_effects=[pe.SimplePatchShadow(offset=(1.2, -1.2), shadow_rgbFace="black", alpha=0.7),
                          pe.Normal()])


def tissue_score(img_b, keep):
    """local contrast on a binned image, 0 outside `keep`"""
    loc = np.sqrt(np.maximum(uniform_filter(img_b ** 2, 5) - uniform_filter(img_b, 5) ** 2, 0))
    return np.where(keep, loc, 0)


def colorbar(fig, v):
    """vertical colorbar at the right edge for the fixed grey range v"""
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(*v), cmap="gray")
    cb = fig.colorbar(sm, cax=fig.add_axes([0.962, 0.1, 0.01, 0.8]))
    cb.ax.tick_params(labelsize=8)
    cb.formatter.set_powerlimits((0, 0))


VR = None    # fixed grey range (--vrange); None = percentiles per image


def levels(img_b, score):
    if VR:
        return VR
    m = score > np.percentile(score[score > 0], 60) if (score > 0).any() else np.ones_like(score, bool)
    v = np.percentile(img_b[m], [1, 99.5]) if m.any() else np.percentile(img_b, [1, 99.5])
    return v if v[1] > v[0] else (img_b.min(), img_b.max() + 1e-6)


def pick(score_1d, width, n, sep):
    """n window centres (window `width`) with the largest summed score, >= sep apart"""
    s = np.convolve(score_1d, np.ones(max(width, 1)), "same")
    out = []
    for i in np.argsort(s)[::-1]:
        if s[i] <= 0:
            break
        if all(abs(i - j) >= sep for j in out):
            out.append(int(i))
        if len(out) == n:
            break
    return sorted(out)


def cut_figure(cut, name, where, px, seam, label, out):
    """cut: (Z, N) vertical slice through `where`; name 'x-z' or 'y-z'"""
    Z, N = cut.shape
    b = 16
    cb = binned(cut, b)
    xs = np.arange(cb.shape[1]) * b
    keep = (np.abs(xs - N / 2) < 0.45 * N)[None, :] & np.ones((cb.shape[0], 1), bool)
    sc = tissue_score(cb, keep)
    v = levels(cb, sc)
    W10, W50 = N // 10, N // 50
    c10 = [x * b for x in pick(sc.sum(0), W10 // b, 2, W10 // b)]
    zc = (seam[0] + seam[1]) // 2 if seam else Z // 2
    band = sc[max(zc // b - 3, 0):zc // b + 4].sum(0)
    c50 = [x * b for x in pick(band, W50 // b, 3, 2 * W50 // b)]

    fig = plt.figure(figsize=(13.333, 7.5))
    g0 = fig.add_gridspec(1, 1, left=0.05, right=0.95, top=0.93, bottom=0.70)
    g1 = fig.add_gridspec(1, 5, left=0.05, right=0.95, top=0.62, bottom=0.02, wspace=0.08)
    ax = fig.add_subplot(g0[0, 0])
    ax.imshow(cb, cmap="gray", vmin=v[0], vmax=v[1], extent=(0, N, Z, 0), aspect="equal")
    ax.set_title(f"{label}: {name} cut at {where}  ({Z:,} x {N:,} px, {px * 1e3:.4g} um)", fontsize=11)
    if seam:
        for zs in seam:
            ax.axhline(zs, color="yellow", lw=0.8, ls="--")
    scalebar(ax, 0, N, 0, Z, px, 5, "5 mm", 9)
    cols10 = ["gold", "deepskyblue"]
    cols50 = ["tab:red", "tab:orange", "tab:green"]
    for i, (x, c) in enumerate(zip(c10, cols10)):
        x0 = int(np.clip(x - W10 // 2, 0, N - W10))
        ax.add_patch(Rectangle((x0, 0), W10, Z, fill=False, ec=c, lw=1.5, ls="--"))
        a = fig.add_subplot(g1[0, i])
        a.imshow(binned(cut[:, x0:x0 + W10], 4), cmap="gray", vmin=v[0], vmax=v[1],
                 extent=(x0, x0 + W10, Z, 0), aspect="equal")
        if seam:
            for zs in seam:
                a.axhline(zs, color="yellow", lw=0.8, ls="--")
        for x5, c5 in zip(c50, cols50):
            xa = int(np.clip(x5 - W50 // 2, 0, N - W50))
            if x0 <= xa and xa + W50 <= x0 + W10:
                a.add_patch(Rectangle((xa, zc - W50 // 2), W50, W50, fill=False, ec=c5, lw=1.2))
        scalebar(a, x0, x0 + W10, 0, Z, px, 0.5, "0.5 mm", 9)
        a.set_title(f"10x ({W10 * px:.2f} mm wide)", fontsize=10, color=c, pad=2)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(c); sp.set_linewidth(2)
    for i, (x, c) in enumerate(zip(c50, cols50)):
        xa = int(np.clip(x - W50 // 2, 0, N - W50))
        za = int(np.clip(zc - W50 // 2, 0, max(Z - W50, 0)))
        ax.add_patch(Rectangle((xa, za), W50, W50, fill=False, ec=c, lw=1.5))
        a = fig.add_subplot(g1[0, 2 + i])
        a.imshow(cut[za:za + W50, xa:xa + W50], cmap="gray", vmin=v[0], vmax=v[1],
                 extent=(xa, xa + W50, za + W50, za))
        if seam:
            for zs in seam:
                if za <= zs <= za + W50:
                    a.axhline(zs, color="yellow", lw=0.8, ls="--")
        scalebar(a, xa, xa + W50, za, za + W50, px, 0.05, "50 um", 9)
        a.set_title("50x at the level overlap", fontsize=10, color=c, pad=2)
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(c); sp.set_linewidth(2)
    if VR:
        colorbar(fig, VR)
    plt.savefig(out, dpi=400)
    plt.close(fig)
    print("saved", out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rec")
    p.add_argument("prefix")
    p.add_argument("label")
    p.add_argument("--seam", type=int, nargs="*", default=None,
                   help="per level overlap: first and last+1 rec row seen by both levels (pairs)")
    p.add_argument("--px", type=float, default=0.4596e-3, help="pixel, mm")
    p.add_argument("--vrange", type=float, nargs=2, default=None, help="fixed grey range + colorbar")
    p.add_argument("--cuts", type=int, nargs=2, default=None, metavar=("Y", "X"),
                   help="vertical cuts shown in the overview (default: the first of each found)")
    a = p.parse_args()
    global VR
    VR = a.vrange

    with h5py.File(a.rec, "r") as f:
        d = f["exchange/data"]
        Z, N, _ = d.shape
        zm = Z // 2
        xy = binned(d[zm].astype(np.float32), 32)
    odir = os.path.dirname(os.path.abspath(a.rec))
    cuts = {}
    for fn in sorted(glob.glob(f"{odir}/ortho_[xy]*.f32")):
        ax_, v = os.path.basename(fn)[6], int(os.path.basename(fn)[7:-4])
        cuts[(ax_, v)] = np.fromfile(fn, np.float32).reshape(Z, N)
    if not cuts:
        raise SystemExit(f"no ortho_*.f32 next to {a.rec} (step8 --ortho-y/--ortho-x)")
    ys = [v for ax_, v in cuts if ax_ == "y"]
    xs = [v for ax_, v in cuts if ax_ == "x"]
    if a.cuts:                       # the requested ones, if saved
        for ax_, v in (("y", a.cuts[0]), ("x", a.cuts[1])):
            if (ax_, v) not in cuts:
                print(f"no ortho_{ax_}{v}.f32: not shown", flush=True)
        ys = [a.cuts[0]] if ("y", a.cuts[0]) in cuts else []
        xs = [a.cuts[1]] if ("x", a.cuts[1]) in cuts else []

    # ---- 1. overview: x-y + one x-z + one y-z
    n_ = xy.shape[0]
    yy, xx = np.indices(xy.shape)
    sc = tissue_score(xy, np.hypot(yy - n_ / 2, xx - n_ / 2) < 0.42 * n_)
    v = levels(xy, sc)
    fig = plt.figure(figsize=(13.333, 7.5))
    g = fig.add_gridspec(2, 2, left=0.04, right=0.95, top=0.93, bottom=0.04,
                         width_ratios=[1, 1.9], height_ratios=[1, 1], wspace=0.08, hspace=0.25)
    a0 = fig.add_subplot(g[:, 0])
    a0.imshow(xy, cmap="gray", vmin=v[0], vmax=v[1], extent=(0, N, N, 0))
    a0.set_title(f"x-y, slice {zm} of {Z}", fontsize=11)
    scalebar(a0, 0, N, 0, N, a.px, 5, "5 mm", 10)
    for i, (key, col) in enumerate([(("y", ys[0]) if ys else None, "tab:red"),
                                    (("x", xs[0]) if xs else None, "tab:cyan")]):
        if key is None:
            continue
        c = cuts[key]
        cb = binned(c, 16)
        xs_ = np.arange(cb.shape[1]) * 16
        s_ = tissue_score(cb, (np.abs(xs_ - N / 2) < 0.45 * N)[None, :] & np.ones((cb.shape[0], 1), bool))
        vv = levels(cb, s_)
        ax = fig.add_subplot(g[i, 1])
        ax.imshow(cb, cmap="gray", vmin=vv[0], vmax=vv[1], extent=(0, N, Z, 0), aspect="equal")
        if a.seam:
            for zs in a.seam:
                ax.axhline(zs, color="yellow", lw=0.8, ls="--")
        ax.set_title(f"{'x-z' if key[0] == 'y' else 'y-z'} cut at {key[0]} = {key[1]}"
                     + (f"  (dashed: level overlaps, {len(a.seam) // 2})" if a.seam else ""),
                     fontsize=10, color=col)
        scalebar(ax, 0, N, 0, Z, a.px, 5, "5 mm", 9)
    fig.suptitle(a.label, fontsize=12)
    if VR:
        colorbar(fig, VR)
    out = f"{a.prefix}_ortho.png"
    plt.savefig(out, dpi=400)
    plt.close(fig)
    print("saved", out, flush=True)

    # ---- 2. zooms on each vertical cut
    for (ax_, v_), c in cuts.items():
        name = "x-z" if ax_ == "y" else "y-z"
        cut_figure(c, name, f"{ax_} = {v_}", a.px, a.seam, a.label,
                   f"{a.prefix}_{name.replace('-', '')}_{ax_}{v_}_zoom.png")


if __name__ == "__main__":
    main()
