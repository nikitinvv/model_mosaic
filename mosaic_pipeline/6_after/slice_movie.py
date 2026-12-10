"""Slide-size mp4 through rec.h5.  --cut xz: vertical cuts moving in y; yz: vertical cuts moving
in x; xy: horizontal slices moving in z.  Story: slice at 1x from where the brain starts to S1
(default middle - 700: the middle cut has the axis artifact); then per region (picked on cut S1:
brain in the whole view, spread out, away from the axis): zoom to MAG1 (from 1x for the first,
else zoom out to MAG_OUT while moving there), slice back by SLICE1, zoom to MAG2, slice on by SLICE2.

  1. extract (Polaris, many ranks; PMI_RANK/PMI_SIZE) -> DIR/meta.json, overview.npy, f%04d.npy
     (float32, slide size).  xz / xy: each frame reads only its view (row step + binning when
     zoomed out, a crop when zoomed in).  yz (x is the contiguous axis = the slicing axis): points
     on power-of-2 grids shared by frames; ranks split the z rows, and for each (z, y) one short x
     segment serves every frame using it.
       mpiexec -n 64 --ppn 32 python slice_movie.py extract REC.h5 DIR --cut xz [--s1 S] [--regions U V ...]
     -> DIR/regions.png: the picked regions on the low-res cut
  2. render (anywhere with av + cv2): grey range, scale bar, zoom, slice, overview, colorbar
       python slice_movie.py render DIR OUT.mp4 [--vrange 1.06e-5 1.53e-5] [--label TEXT]
"""
import argparse
import glob
import json
import os
import time

import numpy as np

AXIS = {"xz": "y", "yz": "x", "xy": "z"}     # slicing axis of each cut


def smooth(u):
    """0..1 -> 0..1 with zero speed at both ends"""
    u = np.clip(u, 0, 1)
    return u * u * u * (u * (6 * u - 15) + 10)


class Vol:
    """contiguous float32 (nz, N, N) dataset in an h5 file, read with pread"""

    def __init__(self, fn):
        import h5py
        with h5py.File(fn, "r") as f:
            d = f["exchange/data"]
            self.shape, self.off = d.shape, d.id.get_offset()
        self.fd = os.open(fn, os.O_RDONLY)

    def rows(self, zy, x0, x1, threads=16):
        """rows (z, y) pairs, columns x0:x1 -> (len(zy), x1 - x0); many small reads in threads"""
        from concurrent.futures import ThreadPoolExecutor
        N, ny = self.shape[2], self.shape[1]
        b = np.empty((len(zy), x1 - x0), np.float32)

        def rd(i0):
            for i in range(i0, min(i0 + 256, len(zy))):
                z, y = zy[i]
                os.preadv(self.fd, [b[i]], self.off + ((int(z) * ny + int(y)) * N + x0) * 4)
        if len(zy) <= 256:
            rd(0)
        else:
            if not hasattr(self, "pool"):
                self.pool = ThreadPoolExecutor(threads)
            list(self.pool.map(rd, range(0, len(zy), 256)))
        return b



def binned_xy(vol, z, k):
    """x-y slice z binned by k (rows sampled, columns averaged)"""
    n = vol.shape[2] // k * k
    return vol.rows([(z, y) for y in range(k // 2, vol.shape[1], k)], 0, n).reshape(-1, n // k, k).mean(2)


def brain_start(vol, cut, frac, v, k):
    """first slice (from 0) where tissue spans over `frac` of its widest extent"""
    thr = v[0] + 0.25 * (v[1] - v[0])
    nz, N = vol.shape[0], vol.shape[2]
    if cut == "xy":                           # rows y = N/2 of sampled z
        z = np.arange(0, nz, max(1, nz // 400))
        w = (np.stack([vol.rows([(q, N // 2)], 0, N)[0, ::8] for q in z]) > thr).mean(1)
        return int(z[np.argmax(w > frac * w.max())])
    t = np.max([binned_xy(vol, z, k) for z in (np.linspace(0.1, 0.9, 5) * nz).astype(int)], 0) > thr
    w = t.mean(1) if cut == "xz" else t.mean(0)
    return int(np.argmax(w > frac * w.max())) * k


def lowres_cut(vol, cut, s, k):
    """cut at s, k x k block means (xz, xy); yz: k-step (z, y) points, each the mean of k px in x"""
    nz, N = vol.shape[0], vol.shape[2]
    if cut == "xy":
        return binned_xy(vol, s, k)
    if cut == "xz":
        return bin_cols(vol.rows([(z, s) for z in range(k // 2, nz, k)], 0, N // k * k), k)
    zs, ys = range(k // 2, nz, k), range(k // 2, N, k)
    x0 = min(max(0, s - k // 2), N - k)
    return vol.rows([(z, y) for z in zs for y in ys], x0, x0 + k).mean(1).reshape(len(zs), len(ys))


def pick_regions(img, k, cut, n, boxes, v):
    """n view centres (cut px) on the low-res cut img: boxes [(w, h, min tissue fraction), ...]
    centred there must be brain; first nearest the centre, then farthest-point; away from the axis"""
    import cv2
    H, W = img.shape
    t = (cv2.blur(img, (3, 3)) > v[0] + 0.3 * (v[1] - v[0])).astype(np.float32)
    ok = np.ones_like(t, bool)
    for w, h, f in boxes:
        bw, bh = max(1, int(w / k)), max(1, int(h / k))
        ok &= cv2.boxFilter(t, -1, (bw, bh), borderType=cv2.BORDER_CONSTANT) >= f
        ok[:bh // 2 + 1], ok[-(bh // 2) - 1:], ok[:, :bw // 2 + 1], ok[:, -(bw // 2) - 1:] = 0, 0, 0, 0
    w2, h2 = boxes[-1][0] / k, boxes[-1][1] / k        # the axis must stay out of the last view
    yy, xx = np.indices(t.shape)
    if cut == "xy":
        ok &= (abs(xx - W / 2) > w2 / 2 + 3) | (abs(yy - H / 2) > h2 / 2 + 3)
    else:
        ok &= abs(xx - W / 2) > w2 / 2 + 3
    cand = np.argwhere(ok)
    if len(cand) == 0:
        raise SystemExit("no region with brain in the whole view: give --regions")
    d0 = np.hypot(cand[:, 0] - H / 2, cand[:, 1] - W / 2)
    pick = [cand[np.argmin(d0)]]
    while len(pick) < n:                      # farthest point; MAG2 views must not overlap
        d = np.min([np.hypot(*(cand - p).T) for p in pick], 0)
        if d.max() < 1.2 * boxes[-1][0] / k:
            break
        pick.append(cand[np.argmax(d)])
    order = [pick.pop(0)]                     # nearest-neighbour tour from the first
    while pick:
        j = int(np.argmin([np.hypot(*(q - order[-1])) for q in pick]))
        order.append(pick.pop(j))
    return np.array([[(q[1] + 0.5) * k, (q[0] + 0.5) * k] for q in order]), t


def plan(f, H, W, ow, oh, grid=False):
    """frame (s, cu, cv, h) on an H x W cut -> block rows, columns U0:U1, step m, affine.
    default: rows V0 + m/2 :: m, columns binned by m (m ~ px per output px / 2);
    grid: m = 2^k nearest px per output px, rows and columns sampled at multiples of m"""
    s, cu, cv, h = f
    r = h / oh                                # cut px per output px
    m = 2 ** int(round(np.log2(max(r, 1)))) if grid else max(1, int(r // 2))
    vw = h * ow / oh
    a = m if grid else 1
    U0 = max(0, int(cu - vw / 2) // a * a - 2 * m)
    U1 = min(W, int(cu + vw / 2) + 2 * m)
    U1 = U0 + max(0, U1 - U0) // m * m
    V0 = max(0, int(cv - h / 2) // a * a - 2 * m)
    V1 = min(H, int(cv + h / 2) + 2 * m)
    half = 0.5 if grid else m / 2             # block sample i sits at U0 + i m + half
    # output pixel u -> cut coordinate cu - vw/2 + (u + 0.5) r -> block index (. - U0 - half) / m
    M = np.array([[r / m, 0, (cu - vw / 2 + 0.5 * r - U0 - half) / m],
                  [0, r / m, (cv - h / 2 + 0.5 * r - V0 - half) / m]])
    return range(V0 + (0 if grid else m // 2), V1, m), U0, U1, m, M


def finish(b, m, M, ow, oh):
    """block (rows sampled, columns already binned by m) -> oh x ow"""
    import cv2
    s = M[0, 0]
    if b.size == 0:
        return np.zeros((oh, ow), np.float32)
    if s > 1:
        b = cv2.GaussianBlur(b, (0, 0), 0.45 * s)
    return cv2.warpAffine(b, M, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def bin_cols(b, m):
    return b.reshape(b.shape[0], -1, m).mean(2) if m > 1 and b.size else b


def wait_files(pattern, n):
    while len(glob.glob(pattern)) < n:
        time.sleep(1)


def extract(a):
    rank, size = int(os.environ.get("PMI_RANK", 0)), int(os.environ.get("PMI_SIZE", 1))
    vol = Vol(a.rec)
    nz, N = vol.shape[0], vol.shape[2]
    H, W = (N, N) if a.cut == "xy" else (nz, N)
    ow, oh = a.size
    os.makedirs(a.dir, exist_ok=True)
    meta_f = os.path.join(a.dir, "meta.json")
    if rank == 0 and not os.path.exists(meta_f):
        k = max(1, N // 1024)
        np.save(os.path.join(a.dir, "overview.npy"), binned_xy(vol, nz // 2, k))   # x-y, for the inset
        mid = nz // 2 if a.cut == "xy" else N // 2
        s1 = a.s1 if a.s1 is not None else mid - 700
        s0 = a.s0 if a.s0 is not None else brain_start(vol, a.cut, a.start_frac, a.vrange, k) + a.start_margin
        asp = ow / oh
        h0 = max(H, W / asp)                  # full view: frame-shaped window holding the whole cut
        c0 = np.array([W / 2, H / 2])
        h1, h2, ho = h0 / a.mag1, h0 / a.mag2, h0 / a.mag_out
        if a.regions:
            reg = np.array(a.regions, float).reshape(-1, 2)
        else:
            kr = max(1, N // 512)
            img = lowres_cut(vol, a.cut, s1, kr)
            reg, t = pick_regions(img, kr, a.cut, a.nreg,
                                  [(h1 * asp, h1, a.tissue1), (h2 * asp, h2, 0.97)], a.vrange)
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(12, 12 * img.shape[0] / img.shape[1] + 1))
            ax.imshow(img, cmap="gray", vmin=a.vrange[0], vmax=a.vrange[1], extent=(0, W, H, 0))
            ax.contour(t, [0.5], colors="c", linewidths=0.5, extent=(0, W, 0, H), origin="upper")
            for j, (u, v_) in enumerate(reg):
                for hh, col in ((h1, "y"), (h2, "r")):
                    ax.add_patch(plt.Rectangle((u - hh * asp / 2, v_ - hh / 2), hh * asp, hh, fill=False, ec=col))
                ax.text(u, v_, str(j + 1), color="r", ha="center", va="center", weight="bold")
            fig.savefig(os.path.join(a.dir, "regions.png"), dpi=100)
        F = lambda t_: max(2, int(t_ * a.fps))              # noqa: E731
        fr = []                               # (s, cu, cv, h) per frame

        def seg(n, fs, fc, fh):               # n frames, u = 1/n .. 1
            for i in range(1, n + 1):
                u = i / n
                fr.append((int(round(fs(u))), *fc(u), fh(u)))

        def zoom(c, s_, ha, hb, n):           # exponential zoom ha -> hb, target c stays put on screen
            ca = np.array(fr[-1][1:3]) if fr else c0
            seg(n, lambda u: s_, lambda u: c + (ca - c) * (hb ** smooth(u) * ha ** (1 - smooth(u)) - hb)
                / (ha - hb), lambda u: ha * (hb / ha) ** smooth(u))

        fr.append((s0, *c0, h0))
        seg(F(a.slice0_s) - 1, lambda u: s0 + (s1 - s0) * smooth(u), lambda u: c0, lambda u: h0)
        sc = s1
        for j, c in enumerate(reg):
            if j == 0:
                zoom(c, sc, h0, h1, F(a.zoom0_s))
            else:                             # zoom out to MAG_OUT while moving, in to MAG1
                ce, n = np.array(fr[-1][1:3]), F(a.move_s)
                seg(n, lambda u: sc, lambda u: ce + (c - ce) * smooth(u),
                    lambda u: (h2 * (ho / h2) ** (np.sin(np.pi * u) ** 2) if u < 0.5 else
                               h1 * (ho / h1) ** (np.sin(np.pi * u) ** 2)))
            seg(F(a.slice1_s), lambda u: sc - a.slice1 * smooth(u), lambda u: c, lambda u: h1)
            sc -= a.slice1
            zoom(c, sc, h1, h2, F(a.zoom_s))
            seg(F(a.slice2_s), lambda u: sc + a.slice2 * smooth(u), lambda u: c, lambda u: h2)
            sc += a.slice2
        meta = dict(rec=a.rec, cut=a.cut, nz=nz, N=N, s0=s0, s1=s1, h0=h0, regions=reg.tolist(), fps=a.fps,
                    size=[ow, oh], px=a.px, frames=[[float(q) for q in f_] for f_ in fr])
        if a.cut == "yz":                     # per-frame raw blocks, filled by row
            os.makedirs(os.path.join(a.dir, "raw"), exist_ok=True)
            for i, f_ in enumerate(meta["frames"]):
                rows, U0, U1, m, _ = plan(f_, H, W, ow, oh, True)
                with open(os.path.join(a.dir, "raw", f"r{i:04d}.f32"), "wb") as f:
                    f.truncate(len(rows) * ((U1 - U0) // m) * 4)
        with open(meta_f + ".tmp", "w") as f:
            json.dump(meta, f)
        os.replace(meta_f + ".tmp", meta_f)
        print(f"{a.cut}: {AXIS[a.cut]} {s0} -> {s1}, regions {reg.astype(int).tolist()}, {len(fr)} frames, "
              f"{size} ranks",
              flush=True)
    wait_files(meta_f, 1)
    meta = json.load(open(meta_f))
    frames = meta["frames"]
    todo = [i for i in range(rank, len(frames), size)
            if not os.path.exists(os.path.join(a.dir, f"f{i:04d}.npy"))]
    if a.cut == "yz":
        fill_yz(vol, a.dir, frames, H, W, ow, oh, rank, size)
    for i in todo:
        out = os.path.join(a.dir, f"f{i:04d}.npy")
        rows, U0, U1, m, M = plan(frames[i], H, W, ow, oh, a.cut == "yz")
        s = int(frames[i][0])
        if a.cut == "yz":
            fn = os.path.join(a.dir, "raw", f"r{i:04d}.f32")
            b = np.fromfile(fn, np.float32).reshape(len(rows), -1)
        elif a.cut == "xz":
            b = bin_cols(vol.rows([(z, s) for z in rows], U0, U1), m)
        else:
            b = bin_cols(vol.rows([(s, y) for y in rows], U0, U1), m)
        np.save(out + ".tmp.npy", finish(b, m, M, ow, oh))
        os.replace(out + ".tmp.npy", out)
        if a.cut == "yz":
            os.remove(fn)
        if rank == 0:
            print(f"frame {i}/{len(frames)}", flush=True)


def fill_yz(vol, dir_, frames, H, W, ow, oh, rank, size):
    """rank owns every size-th z of a fixed shuffle (rows at multiples of 16 are used by every zoom
    level: shuffling spreads them).  Per z and grid step m: the frames using z, the union of their
    y samples, and one x segment per y covering all their x -> that row of each frame"""
    done = os.path.join(dir_, "raw", f"done{rank:04d}of{size}")   # z split depends on size
    if not os.path.exists(done):
        P = [plan(f, H, W, ow, oh, True) for f in frames]
        X = np.array([int(f[0]) for f in frames])
        fds, nread, nbytes, t0 = {}, 0, 0, time.time()
        prog = os.path.join(dir_, "raw", f"prog{rank:04d}of{size}")      # rows finished (resume)
        ndone = int(open(prog).read()) if os.path.exists(prog) else 0
        mine = np.random.RandomState(0).permutation(H)[rank::size]
        for n_, z in enumerate(mine):
            z = int(z)
            if n_ < ndone:
                continue
            use = [i for i, p in enumerate(P) if z in p[0]]
            for m in sorted({P[i][3] for i in use}):
                g = [i for i in use if P[i][3] == m]
                ya, yb = min(P[i][1] for i in g), max(P[i][2] for i in g)
                xa, xb = X[g].min() // 1024 * 1024, X[g].max() + 1
                ys = range(ya, yb, m)
                seg = vol.rows([(z, y) for y in ys], xa, xb)            # (len(ys), xb - xa)
                nread, nbytes = nread + len(ys), nbytes + seg.nbytes
                for i in g:
                    rows, U0, U1 = P[i][:3]
                    row = seg[(U0 - ya) // m:(U1 - ya) // m, X[i] - xa]
                    if i not in fds:
                        fds[i] = os.open(os.path.join(dir_, "raw", f"r{i:04d}.f32"), os.O_WRONLY)
                    os.pwrite(fds[i], np.ascontiguousarray(row).tobytes(), (z - rows.start) // m * row.size * 4)
            with open(prog + ".tmp", "w") as f:
                f.write(str(n_ + 1))
            os.replace(prog + ".tmp", prog)
            if rank == 0 and n_ % 20 == 0:
                print(f"yz rows: {n_ + 1}/{len(mine)}, {nread} reads, {nbytes / 2**30:.1f} GiB, "
                      f"{time.time() - t0:.0f} s", flush=True)
        for fd in fds.values():
            os.close(fd)
        open(done, "w").close()
    wait_files(os.path.join(dir_, "raw", f"done*of{size}"), size)


def nice_bar(width_mm):
    """scale bar length (mm) of about 1/20 of the view width, and its label"""
    t = width_mm / 20
    e = 10 ** np.floor(np.log10(t))
    L = max(q for q in (1, 2, 5) if q * e <= t) * e
    return L, (f"{L:g} mm" if L >= 1 else f"{L * 1e3:g} um")


G = {}                                        # render state, one figure per worker process


def setup(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    SH = [pe.withStroke(linewidth=3, foreground="black")]

    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    cut = meta.get("cut", "xz")
    ow, oh = meta["size"]
    N, px, h0 = meta["N"], meta["px"], meta["h0"]
    asp, v = ow / oh, a.vrange
    dpi, fs = 100, oh / 1080
    fig = plt.figure(figsize=(ow / dpi, oh / dpi), dpi=dpi, facecolor="black")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    im = ax.imshow(np.zeros((oh, ow), np.float32), cmap="gray", vmin=v[0], vmax=v[1],
                   extent=(0, ow, oh, 0), interpolation="nearest")
    ax.text(0.015 * ow, 0.03 * oh, a.label, color="white", fontsize=20 * fs, weight="bold", va="top",
            path_effects=SH)
    tz = ax.text(0.015 * ow, 0.03 * oh + 34 * fs * dpi / 72, "", color="#ffd23f", fontsize=18 * fs,
                 weight="bold", va="top", path_effects=SH)
    bar, = ax.plot([], [], color="white", lw=5 * fs, solid_capstyle="butt",
                   path_effects=[pe.withStroke(linewidth=8 * fs, foreground="black")])
    tbar = ax.text(0, 0, "", color="white", fontsize=16 * fs, weight="bold", ha="center", va="bottom",
                   path_effects=SH)
    iw = 0.15                                 # x-y overview inset, top right
    axo = fig.add_axes([0.955 - iw, 0.97 - iw * asp, iw, iw * asp])
    axo.imshow(np.load(os.path.join(a.dir, "overview.npy")), cmap="gray", vmin=v[0], vmax=v[1],
               extent=(0, N, N, 0))
    axo.set_xticks([])
    axo.set_yticks([])
    for sp in axo.spines.values():
        sp.set_color("#a0a0a0")
    line, = axo.plot([], [], color="#3fc1ff", lw=1.2 * fs)       # cut position
    seg, = axo.plot([], [], color="#ffd23f", lw=3 * fs)          # visible part of the cut
    box = axo.add_patch(Rectangle((0, 0), 1, 1, fill=False, ec="#ffd23f", lw=1.5 * fs, visible=False))
    sm = plt.cm.ScalarMappable(norm=plt.Normalize(*v), cmap="gray")
    cb = fig.colorbar(sm, cax=fig.add_axes([0.972, 0.1, 0.01, 0.5]))
    cb.ax.tick_params(labelsize=11 * fs, colors="white")
    cb.formatter.set_powerlimits((0, 0))
    cb.ax.yaxis.get_offset_text().set(color="white", fontsize=11 * fs)
    cb.outline.set_edgecolor("white")
    G.update(locals())


def draw(i):
    """frame i with overlays -> RGB array"""
    g = G
    a, meta, cut, N, px, h0, asp, ow, oh, fs = (g[q] for q in "a meta cut N px h0 asp ow oh fs".split())
    im, tz, bar, tbar, line, seg, box, fig = (g[q] for q in "im tz bar tbar line seg box fig".split())
    s, cu, cv, h = meta["frames"][i]
    if True:
        im.set_data(np.load(os.path.join(a.dir, f"f{i:04d}.npy")))
        tz.set_text(f"{h0 / h:.1f}x   {AXIS[cut]} = {int(s)}   view {h * asp * px:.2f} x {h * px:.2f} mm")
        L, txt = nice_bar(h * asp * px)
        Lp = L / px * oh / h
        bx, by = 0.04 * ow, 0.93 * oh
        bar.set_data([bx, bx + Lp], [by, by])
        tbar.set_position((bx + Lp / 2, by - 10 * fs))
        tbar.set_text(txt)
        u0, u1 = max(0, cu - h * asp / 2), min(N, cu + h * asp / 2)
        if cut == "xz":
            line.set_data([0, N], [s, s])
            seg.set_data([u0, u1], [s, s])
        elif cut == "yz":
            line.set_data([s, s], [0, N])
            seg.set_data([s, s], [u0, u1])
        else:
            box.set_bounds(cu - h * asp / 2, cv - h / 2, h * asp, h)
            box.set_visible(h0 / h > 1.5)
        fig.canvas.draw()
        return np.ascontiguousarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])


def render(a):
    """overlays in a.jobs worker processes, encoding (x264) here, in frame order"""
    import multiprocessing as mp

    import av
    meta = json.load(open(os.path.join(a.dir, "meta.json")))
    ow, oh = meta["size"]
    n = len(meta["frames"])
    out = av.open(a.out, "w", format="mp4", options={"movflags": "+faststart"})   # index first: plays at once
    st = out.add_stream("libx264", rate=meta["fps"])
    st.width, st.height, st.pix_fmt = ow, oh, "yuv420p"
    st.options = {"crf": str(a.crf), "preset": "medium"}
    with mp.get_context("fork").Pool(a.jobs, initializer=setup, initargs=(a,)) as pool:
        for i, rgb in enumerate(pool.imap(draw, range(n), chunksize=2)):
            for pk in st.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                out.mux(pk)
            if i % 200 == 0:
                print(f"frame {i}/{n}", flush=True)
    for pk in st.encode():
        out.mux(pk)
    out.close()
    print("saved", a.out, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    e = sp.add_parser("extract")
    e.add_argument("rec")
    e.add_argument("dir")
    e.add_argument("--cut", choices=["xz", "yz", "xy"], default="xz")
    e.add_argument("--s0", type=int, default=None, help="first slice (default: brain start + margin)")
    e.add_argument("--s1", type=int, default=None, help="slice at full zoom (default: middle - 700)")
    e.add_argument("--start-frac", type=float, default=0.3, help="brain start: tissue width fraction")
    e.add_argument("--start-margin", type=int, default=200, help="px past the brain start")
    e.add_argument("--regions", type=float, nargs="+", default=None,
                   help="view centres u v [u v ...] (horizontal, vertical in the cut); default: picked")
    e.add_argument("--nreg", type=int, default=3, help="regions to pick")
    e.add_argument("--tissue1", type=float, default=0.4, help="brain fraction needed in the MAG1 view (MAG2: 0.97)")
    e.add_argument("--mag1", type=float, default=4)
    e.add_argument("--mag2", type=float, default=15)
    e.add_argument("--mag-out", type=float, default=3, help="zoom while moving between regions")
    e.add_argument("--slice0-s", type=float, default=8, help="1x slicing to S1")
    e.add_argument("--zoom0-s", type=float, default=8, help="1x -> MAG1 (first region)")
    e.add_argument("--move-s", type=float, default=5, help="MAG2 -> MAG_OUT -> MAG1 while moving")
    e.add_argument("--slice1-s", type=float, default=4, help="slicing at MAG1")
    e.add_argument("--zoom-s", type=float, default=4, help="MAG1 -> MAG2")
    e.add_argument("--slice2-s", type=float, default=6, help="slicing at MAG2")
    e.add_argument("--slice1", type=int, default=800, help="px sliced back at MAG1")
    e.add_argument("--slice2", type=int, default=800, help="px sliced on at MAG2")
    e.add_argument("--fps", type=int, default=30)
    e.add_argument("--size", type=int, nargs=2, default=[3840, 2160])
    e.add_argument("--px", type=float, default=0.4596e-3, help="pixel, mm")
    e.add_argument("--vrange", type=float, nargs=2, default=[1.06e-5, 1.53e-5], help="for brain start")
    r = sp.add_parser("render")
    r.add_argument("dir")
    r.add_argument("out")
    r.add_argument("--vrange", type=float, nargs=2, default=[1.06e-5, 1.53e-5])
    r.add_argument("--label", default="")
    r.add_argument("--crf", type=int, default=18)
    r.add_argument("--jobs", type=int, default=16, help="overlay worker processes")
    a = p.parse_args()
    extract(a) if a.cmd == "extract" else render(a)


if __name__ == "__main__":
    main()
