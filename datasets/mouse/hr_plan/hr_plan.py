#!/usr/bin/env python
"""Plan the high-resolution mosaic of the mouse brain from the low-resolution vertical scan.

Low-res: mouse_brain_L1..L4 (Vieworks, 1.88 um, 5632 x 2748), 180 deg, sample Y = -8.5 ... 3.5 mm.
High-res: Orca, 0.456 um, 4432 x 2368, off-axis 360 deg scans, rings r1.. (sample X) x levels L1.. (sample Y).
The two cameras are aligned (same optical centre), only pixel size and frame size differ.

What it does
  1. rotation axis column in the low-res frame (projection at 0 deg vs mirrored 180 deg)
  2. sign of the image motion for a sample-Y step (overlap of L1/L2 etc.)
  3. brain silhouette (3-class Otsu on -log T, all angles) -> for every row the largest
     distance of tissue from the rotation axis, R(w), w = vertical position in mm
  4. high-res levels: cover the tissue rows with the marmoset step (vertical overlap 273 px)
  5. per level, rings: ring k has the axis at raw column A_k = W - margin + ... see below,
     covers radii up to A_k; use as many rings as R(level) needs.

Axis geometry (from the marmoset s4 scans, which gave sample X = 0.821 + 1.802 (k-1) mm):
  raw axis column  a(X) = (W-1)/2 + d/px + X/px,     d = low-res axis offset from the frame centre (mm)
  ring 1 puts the axis 440 px from the right edge (a = W-441), ring k+1 is 3921 px further.

    python hr_plan.py --out OUTDIR
Writes plan.csv, plan.json, plan.png in OUTDIR.
"""
import argparse
import csv
import json
import os

import h5py
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = "/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/"
LOW = [("mouse_brain_L%d_r1_s1_%d.h5" % (i, 218 + i), y) for i, y in zip((1, 2, 3, 4), (-8.5, -4.5, -0.5, 3.5))]


def load_level(fn, nang, b):
    h = h5py.File(D + fn, "r")
    n = h["exchange/data"].shape[0]
    fl = np.median(h["exchange/data_white"][:5].astype(np.float32), 0)
    dk = 0
    if h["exchange/data_dark"].shape[0]:
        dk = np.median(h["exchange/data_dark"][:5].astype(np.float32), 0)
    idx = np.linspace(0, n - 1, nang).astype(int)
    out = []
    for k in idx:
        t = (h["exchange/data"][k].astype(np.float32) - dk) / np.maximum(fl - dk, 1)
        a = -np.log(np.clip(t, 1e-3, None))
        H, W = a.shape
        out.append(a[:H // b * b, :W // b * b].reshape(H // b, b, W // b, b).mean((1, 3)))
    return np.array(out), h["exchange/data"].shape[1:]


def axis_column(A0, A180, b):
    """a (full-res column) from the 0 deg image and the 180 deg image."""
    B = A180[:, ::-1]
    F = np.fft.rfft(A0 - A0.mean(1, keepdims=True), axis=1)
    G = np.fft.rfft(B - B.mean(1, keepdims=True), axis=1)
    c = np.fft.irfft(F * np.conj(G), n=A0.shape[1], axis=1).sum(0)
    c = np.fft.fftshift(c)
    n = len(c)
    i = int(np.argmax(c))
    y0, y1, y2 = c[i - 1], c[i], c[i + 1]
    d = i + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) - n // 2         # shift in binned px
    # A0(x + d) = B(x), x binned col index of the flipped image: a = (W_b - 1 + d)/2 in binned px
    ab = (n - 1 + d) / 2
    return (ab + 0.5) * b - 0.5


def y_sign(imgs, ys, b, px):
    """sigma = +1: content moves UP in the image (row decreases) when Y increases."""
    step = (ys[1] - ys[0]) * 1000 / px / b                  # binned rows
    res = {}
    for s in (+1, -1):
        sc = []
        for k in range(len(imgs) - 1):
            a, c = imgs[k][0], imgs[k + 1][0]               # angle 0
            sh = int(round(step))
            if s > 0:    # row r of k+1 == row r + sh of k
                x, y = a[sh:], c[:a.shape[0] - sh]
            else:
                x, y = a[:a.shape[0] - sh], c[sh:]
            x = x - x.mean(); y = y - y.mean()
            sc.append((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
        res[s] = np.mean(sc)
    return (1 if res[1] > res[-1] else -1), res


def multi_otsu3(a):
    h, e = np.histogram(a, bins=256)
    p = h / h.sum(); m = np.arange(256)
    P = np.cumsum(p); M = np.cumsum(p * m); mt = M[-1]
    best, bt = -1, (0, 0)
    for i in range(1, 254):
        for j in range(i + 1, 255):
            w0, w1, w2 = P[i], P[j] - P[i], 1 - P[j]
            if min(w0, w1, w2) < 1e-4:
                continue
            m0 = M[i] / w0; m1 = (M[j] - M[i]) / w1; m2 = (mt - M[j]) / w2
            v = w0 * (m0 - mt) ** 2 + w1 * (m1 - mt) ** 2 + w2 * (m2 - mt) ** 2
            if v > best:
                best, bt = v, (i, j)
    return e[bt[0] + 1], e[bt[1] + 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--nang", type=int, default=40)
    ap.add_argument("--bin", type=int, default=4)
    ap.add_argument("--px-lo", type=float, default=1.8797)
    ap.add_argument("--px-hr", type=float, default=0.456)
    ap.add_argument("--hr-w", type=int, default=4432)
    ap.add_argument("--hr-h", type=int, default=2368)
    ap.add_argument("--ring-step", type=float, default=3921, help="px, horizontal step between rings")
    ap.add_argument("--axis-margin", type=float, default=440, help="px between axis and frame edge at ring 1")
    ap.add_argument("--level-step", type=float, default=2095, help="px, vertical step between levels")
    ap.add_argument("--margin-xy", type=float, default=0.15, help="mm safety around tissue (radius and z)")
    ap.add_argument("--thr", type=float, default=None, help="manual -logT threshold for tissue (default: 3-class Otsu)")
    ap.add_argument("--w-start", type=float, default=None, help="Y (mm) where the brain starts (overrides the mask)")
    ap.add_argument("--w-end", type=float, default=None, help="Y (mm) where the brain ends (overrides the mask)")
    ap.add_argument("--y-first", type=float, default=None, help="sample Y (mm) of the first level (centre of its frame); levels follow upward")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    b = a.bin

    imgs, ys = [], [y for _, y in LOW]
    for fn, y in LOW:
        im, (H, W) = load_level(fn, a.nang, b)
        imgs.append(im)
        print(fn, im.shape, flush=True)
    Hb, Wb = imgs[0].shape[1:]

    # 1. axis
    ax = [axis_column(im[0], im[-1], b) for im in imgs]
    print("axis column per level:", np.round(ax, 2))
    a_lo = float(np.median(ax))
    d_mm = (a_lo - (W - 1) / 2) * a.px_lo / 1000
    print("axis %.2f px, offset from centre %.4f mm" % (a_lo, d_mm))

    # 2. y sign
    sig, sc = y_sign(imgs, ys, b, a.px_lo)
    print("y sign sigma =", sig, "ncc", sc)

    # 3. silhouette
    allA = np.concatenate([im[::4].ravel() for im in imgs])
    t1, t2 = multi_otsu3(allA) if a.thr is None else (0, a.thr)
    thr = t1 if a.thr is None else a.thr          # lower class boundary traces the whole brain outline
    print("tissue threshold -logT > %.3f (classes at %.3f, %.3f)" % (thr, t1, t2))
    cols = (np.arange(Wb) + 0.5) * b - 0.5
    rad = np.abs(cols - a_lo) * a.px_lo / 1000                      # mm
    w_all, R_all, N_all = [], [], []
    for im, y in zip(imgs, ys):
        m = im > thr
        try:
            from scipy.ndimage import binary_opening
            m = np.array([binary_opening(x, np.ones((3, 3))) for x in m])
        except Exception:
            pass
        R = np.where(m.any(0), m.any(0) * rad[None, :], 0).max(1) if False else (m * rad[None, None, :]).max((0, 2))
        rows = (np.arange(Hb) + 0.5) * b - 0.5
        w = (rows - (H - 1) / 2) * a.px_lo / 1000 + sig * y
        w_all.append(w); R_all.append(R); N_all.append(m.any((0, 2)))
    w = np.concatenate(w_all); R = np.concatenate(R_all); tis = np.concatenate(N_all)
    o = np.argsort(w); w, R, tis = w[o], R[o], tis[o]
    wt = w[(R > 0)]
    wmin, wmax = wt.min(), wt.max()
    if a.w_start is not None:
        wmin = a.w_start
    if a.w_end is not None:
        wmax = a.w_end
    print("tissue vertical range w = %.3f ... %.3f mm (%.2f mm), max radius %.3f mm" % (wmin, wmax, wmax - wmin, R.max()))

    # 4. levels
    hr_h = a.hr_h * a.px_hr / 1000
    step = a.level_step * a.px_hr / 1000
    lo, hi = wmin - a.margin_xy, wmax + a.margin_xy
    n = max(1, int(np.ceil((hi - lo - hr_h) / step)) + 1)
    c0 = (lo + hi) / 2 - (n - 1) * step / 2                         # centres, symmetric about the tissue
    centres = c0 + step * np.arange(n)
    if a.y_first is not None:
        assert sig == 1, "--y-first assumes Y up = content up"
        n = max(1, int(np.ceil((hi - hr_h / 2 - a.y_first) / step - 1e-9)) + 1)
        centres = a.y_first + step * np.arange(n)
    Ys = sig * centres
    order = np.argsort(Ys)
    Ys = Ys[order]; centres = sig * Ys

    # 5. rings
    A0 = 1812 + 0.2 / (a.px_hr / 1000)          # axis column at X = 0 (sandstone_hr x01)
    A1 = a.hr_w - 1 - a.axis_margin             # radius covered by ring 1 (px)
    rows_out = []
    for li, (Y, wc) in enumerate(zip(Ys, centres), 1):
        sel = (w >= wc - hr_h / 2) & (w <= wc + hr_h / 2)
        Rl = (R[sel].max() if sel.any() else 0.0) + a.margin_xy
        nr = 1
        while (A1 + (nr - 1) * a.ring_step) * a.px_hr / 1000 < Rl:
            nr += 1
        for r in range(1, nr + 1):
            # sandstone_hr: raw axis column a(X) = A0 - X/px (content moves left as X grows), A0 = 1812 + 0.2/px
            X = (A0 - a.axis_margin + (r - 1) * a.ring_step) * a.px_hr / 1000
            rows_out.append(dict(level=li, ring=r, SampleInX=round(X, 3), SampleInY=round(float(Y), 3),
                                 Rneeded_mm=round(float(Rl), 3), n_rings=nr))
    # scan order: outermost rings first (least dose to the centre), then by level
    rows_out.sort(key=lambda r: (-r["ring"], r["level"]))
    for i, r in enumerate(rows_out, 1):
        r["order"] = i
    with open(os.path.join(a.out, "plan.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_out[0])); wr.writeheader(); wr.writerows(rows_out)
    json.dump(dict(axis_lo_px=a_lo, axis_offset_mm=d_mm, y_sign=sig, tissue_w_mm=[float(wmin), float(wmax)],
                   Rmax_mm=float(R.max()), tiles=rows_out), open(os.path.join(a.out, "plan.json"), "w"), indent=1)
    print("levels %d, tiles %d" % (n, len(rows_out)))
    for r in rows_out:
        print(r)

    # figure
    fig, axs = plt.subplots(1, 2, figsize=(14, 9), gridspec_kw=dict(width_ratios=[1, 1.4]))
    axs[0].plot(R, w, "k"); axs[0].set_ylabel("w, vertical position (mm)"); axs[0].set_xlabel("max tissue radius (mm)")
    axs[0].invert_yaxis()
    for li, (Y, wc) in enumerate(zip(Ys, centres), 1):
        for ax_ in axs:
            ax_.axhspan(wc - hr_h / 2, wc + hr_h / 2, color="C%d" % (li % 10), alpha=0.12)
        nr = max(r["n_rings"] for r in rows_out if r["level"] == li)
        axs[0].text(R.max() * 1.02, wc, "L%d Y=%.2f r1-r%d" % (li, Y, nr), va="center", fontsize=7)
    m = imgs[1][0] > thr
    axs[1].imshow(imgs[1][0], cmap="gray", extent=[(0 - a_lo) * a.px_lo / 1000, (W - a_lo) * a.px_lo / 1000,
                                                    (H - 1) / 2 * -a.px_lo / 1000 + sig * ys[1] + H * a.px_lo / 1000,
                                                    (H - 1) / 2 * -a.px_lo / 1000 + sig * ys[1]])
    axs[1].contour(np.linspace((0 - a_lo) * a.px_lo / 1000, (W - a_lo) * a.px_lo / 1000, Wb),
                   np.linspace(-(H - 1) / 2 * a.px_lo / 1000 + sig * ys[1] + 0, H * a.px_lo / 1000 - (H - 1) / 2 * a.px_lo / 1000 + sig * ys[1], Hb),
                   m.astype(float), [0.5], colors="r", linewidths=0.6)
    axs[1].set_title("L2 angle 0, tissue mask (red); x = distance from axis (mm)")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "plan.png"), dpi=80)


if __name__ == "__main__":
    main()
