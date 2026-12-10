"""2-BM flat-field fix (mirror stripes that move during the scan) and axis-tilt
correction, for the mosaic pipeline.  Same method as tomocupy --fix-2bm-flats
(tomocupy_flat, src/tomocupy/processing/fix_2bm_flats.py):

* dynamic flat field: flat_i = M + sum_k w_k(i) EF_k, EF = leading eigenflats
  of the dark-subtracted flats; w fitted per projection by IRLS (~L1) on the
  vertical gradient of the corrected -log image, which is linear in w:
  -log(T0 / (1 + w.E)) ~ -log(T0) + w.E, E = EF / M
* tilted destripe: per projection, median profiles of -log T along lines
  tilted by the stripe angle, in column blocks, high-passed in z; subtracted
  along the same tilted lines (only 1D profiles are resampled)

Split for the row-slab pipeline: the profiles need whole projections, so
fix2bm_prepass.py computes them (and w) once per scan; stitch_fold.py applies
them to its row slabs with stripe_map().
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d as gaussian_filter1d_np

try:
    import cupy as cp
    from cupyx.scipy.ndimage import map_coordinates, gaussian_filter1d
except ImportError:          # init can run without a GPU
    cp = None


# ------------------------------------------------------------------ setup (CPU)
def block_profiles_np(L, nblocks, sigma):
    """High-passed median row profiles of column blocks, (nz, nblocks)."""
    nz, nx = L.shape
    w = nx // nblocks
    prof = np.median(L[:, :nblocks * w].reshape(nz, nblocks, w), axis=2)
    return prof - gaussian_filter1d_np(prof, sigma, axis=0, mode="reflect")


def estimate_tilt(flat_mean, nblocks=16, sigma=20, max_angle=3.0):
    """Stripe tilt (deg) from the mean flat: a stripe through z0 at the image
    center lies on z = z0 + tan(angle) * (x - xc).  Returns (angle, quality)."""
    L = np.log(np.maximum(flat_mean, 1))
    nz, nx = L.shape
    w = nx // nblocks
    p = block_profiles_np(L, nblocks, sigma) * np.hanning(nz)[:, None]
    p -= p.mean(0)
    p /= np.linalg.norm(p, axis=0) + 1e-12
    xb = np.arange(nblocks) * w + (w - 1) / 2
    ic = nblocks // 2
    fp = np.fft.rfft(p, n=2 * nz, axis=0)
    cc = np.fft.irfft(np.conj(fp[:, ic:ic + 1]) * fp, n=2 * nz, axis=0)
    shifts, wts = [], []
    for b in range(nblocks):
        r = int(abs(xb[b] - xb[ic]) * np.tan(np.radians(max_angle))) + 3
        lags = np.arange(-r, r + 1)
        c = cc[lags % (2 * nz), b]
        k = int(np.argmax(c))
        d = 0.0
        if 0 < k < len(c) - 1 and (c[k - 1] - 2 * c[k] + c[k + 1]) != 0:
            d = 0.5 * (c[k - 1] - c[k + 1]) / (c[k - 1] - 2 * c[k] + c[k + 1])
        shifts.append(lags[k] + d)
        wts.append(max(c[k], 0) ** 2)
    shifts, wts = np.array(shifts), np.array(wts)
    G = np.stack([xb - xb[ic], np.ones(nblocks)], 1)
    sw = np.sqrt(wts)
    slope = np.linalg.lstsq(G * sw[:, None], shifts * sw, rcond=None)[0][0]
    angle = float(np.degrees(np.arctan(slope)))
    q = float(np.mean(np.sqrt(wts)))
    if abs(angle) > max_angle or q < 0.3:
        angle = 0.0
    return angle, q


def eigenflats(F, K):
    """F: (nf, nz, nx) dark-subtracted flats (float32).  Returns M, EF (K, nz, nx)
    with unit-norm eigenflats and a deterministic sign (largest |value| > 0),
    and the relative eigenvalue spectrum."""
    nf = F.shape[0]
    M = F.mean(0)
    X = (F - M).reshape(nf, -1)
    G = (X.astype(np.float64) @ X.T.astype(np.float64))
    ev, U = np.linalg.eigh(G)
    ev, U = ev[::-1], U[:, ::-1]
    K = max(0, min(K, nf - 1))
    EF = ((U[:, :K].T.astype(np.float32) @ X) /
          np.sqrt(ev[:K, None]).astype(np.float32)).reshape(K, *F.shape[1:])
    for k in range(K):                       # fix the sign: reproducible weights
        if EF[k].ravel()[np.argmax(np.abs(EF[k]))] < 0:
            EF[k] *= -1
    return M, EF, ev / ev[0]


# ------------------------------------------------------------ prepass (GPU)
class Fix2bmGPU:
    """Per-projection DFF weights and tilted stripe profiles on full frames."""

    def __init__(self, M, EF, angle, nblocks, sigma, dark):
        nz, nx = M.shape
        self.nz, self.nx = nz, nx
        self.dark = cp.asarray(dark, cp.float32)
        self.M = cp.asarray(M, cp.float32)
        self.K = EF.shape[0]
        if self.K:
            Mg = self.M
            valid = Mg > 0.01 * cp.median(Mg)
            self.E = cp.where(valid, cp.asarray(EF) / cp.where(valid, Mg, 1), 0).astype(cp.float32)
            self.dE = cp.diff(self.E, axis=1).reshape(self.K, -1)
        a = np.tan(np.radians(angle))
        self.nb, self.w, self.sigma = nblocks, nx // nblocks, sigma
        xc = (nx - 1) / 2
        z = cp.arange(nz, dtype=cp.float32)[:, None]
        x = cp.arange(nblocks * self.w, dtype=cp.float32)[None, :]
        self.coords = cp.stack([cp.broadcast_to(z + a * (x - xc), (nz, nblocks * self.w)),
                                cp.broadcast_to(x, (nz, nblocks * self.w))])

    def weights(self, L0, niter=4):
        g = cp.diff(L0, axis=0).ravel()
        wt = cp.ones_like(g)
        for _ in range(niter):
            Aw = self.dE * wt
            H = Aw @ self.dE.T
            wk = cp.linalg.solve(H + 1e-9 * cp.trace(H) * cp.eye(self.K, dtype=H.dtype), -(Aw @ g))
            wt = 1 / cp.maximum(cp.abs(g + wk @ self.dE), 1e-3)
        return wk

    def process(self, proj):
        """proj: raw (nz, nx) frame -> (w (K,), profiles (nblocks, nz)), both float32 numpy."""
        t0 = (cp.asarray(proj, cp.float32) - self.dark) / (self.M + 1e-3)
        t0 = cp.where(t0 > 0, t0, cp.float32(1))
        L = -cp.log(t0)
        if self.K:
            wk = self.weights(L)
            L += cp.log(cp.maximum(1 + cp.tensordot(wk, self.E, 1), 0.1))
        else:
            wk = cp.zeros(0, cp.float32)
        s = map_coordinates(L, self.coords, order=1, mode="nearest")
        prof = cp.median(s.reshape(self.nz, self.nb, self.w), axis=2).T   # (nb, nz)
        prof -= gaussian_filter1d(prof, self.sigma, axis=1, mode="reflect")
        return wk.astype(cp.float32).get(), prof.astype(cp.float32).get()


# ----------------------------------------------------------- slab apply (GPU)
def stripe_map(prof, rows, nx, angle, nblocks, zp0):
    """Stripe map (NT, len(rows), nx) for detector rows `rows` from profiles
    prof (NT, nblocks, Zp) holding detector rows [zp0, zp0 + Zp):
    stripe(z, x) = prof[b(x), z - a (x - xc)], linear in both (cupy)."""
    a = np.tan(np.radians(angle))
    w = nx // nblocks
    xc = (nx - 1) / 2
    x = cp.arange(nx, dtype=cp.float32)
    bf = cp.clip((x - (w - 1) / 2) / w, 0, nblocks - 1)
    b0 = cp.minimum(cp.floor(bf).astype(cp.int32), nblocks - 2) if nblocks > 1 else cp.zeros(nx, cp.int32)
    wb = (bf - b0) if nblocks > 1 else cp.zeros(nx, cp.float32)
    z = cp.asarray(np.asarray(rows, np.float32))[:, None] - a * (x[None, :] - xc) - zp0
    Zp = prof.shape[2]
    z = cp.clip(z, 0, Zp - 1)
    z0 = cp.minimum(cp.floor(z).astype(cp.int32), Zp - 2)
    wz = z - z0
    P = cp.asarray(prof)
    b1 = b0 + 1 if nblocks > 1 else b0
    out = ((1 - wb) * ((1 - wz) * P[:, b0[None, :], z0] + wz * P[:, b0[None, :], z0 + 1]) +
           wb * ((1 - wz) * P[:, b1[None, :], z0] + wz * P[:, b1[None, :], z0 + 1]))
    return out


def tilt_shift(d, r_ext0, rows, slope, dx, xc, zc):
    """Make a tilted rotation axis vertical and move it by dx columns.
    d (NT, Rext, W) holds detector rows [r_ext0, r_ext0 + Rext); returns
    (NT, len(rows), W) for detector rows `rows`:
        out(x, z) = in(x - dx + slope (z - zc), z - slope (x - xc))
    (a rotation by atan(slope) about (xc, zc) plus a shift, as two shears;
    the error is O(slope^2)).  slope = d(axis column)/d(row) before the fix."""
    NT, Rext, W = d.shape
    x = cp.arange(W, dtype=cp.float32)
    # 1. vertical shear: g(x, z) = in(x, z - slope (x - xc)), for the needed rows
    zr = cp.asarray(np.asarray(rows, np.float32))[:, None]
    # (clipped only at the detector's top/bottom edge; inside, the caller's halo covers it)
    zs = cp.clip(zr - slope * (x[None, :] - xc) - r_ext0, 0, Rext - 1)
    z0 = cp.minimum(cp.floor(zs).astype(cp.int32), Rext - 2)
    fz = zs - z0
    xi = cp.broadcast_to(cp.arange(W)[None, :], z0.shape)
    g = (1 - fz) * d[:, z0, xi] + fz * d[:, z0 + 1, xi]
    # 2. horizontal shear + shift: out(x, z) = g(x - dx + slope (z - zc), z)
    xs = x[None, :] - dx + slope * (zr - zc)
    xs = cp.clip(xs, 0, W - 1)
    x0 = cp.minimum(cp.floor(xs).astype(cp.int32), W - 2)
    fx = xs - x0
    zi = cp.broadcast_to(cp.arange(len(rows))[:, None], x0.shape)
    return (1 - fx) * g[:, zi, x0] + fx * g[:, zi, x0 + 1]
