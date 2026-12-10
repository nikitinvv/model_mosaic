"""FBP1DReal: tomocupy's Fourier-based FBP, one real slice at a time, streamed.

A real slice has a Hermitian spectrum, so only the half grid kx = 0..n (2n x (n+1))
is built: F filter + (-1)^x FFT_x over chunks of angles; S USFFT adjoint scatter onto
the half grid (rows in bands when it does not fit the GPU); Y inverse FFT along y;
X irfft along x, crop, divphi, circle mask.  Numerics follow tomocupy.  n must be even.
"""
from __future__ import annotations

import math

import cupy as cp
import numpy as np

from fbp_pipeline import H2DPipe, PinnedCache, StreamPipe, alloc_pinned


def _wint(n, t):
    """tomocupy FBPFilter._wint"""
    N = len(t)
    s = cp.linspace(1e-40, 1, n)
    tmp1 = cp.arange(n)
    tmp2 = cp.arange(1, n + 2)
    iv = cp.linalg.inv(cp.exp(cp.outer(tmp1, cp.log(s))))
    u = cp.diff(cp.exp(cp.outer(tmp2, cp.log(s))) * cp.tile(
        1.0 / tmp2[..., cp.newaxis], [1, n]))
    W1 = cp.matmul(iv, u[1:n + 1, :])
    W2 = cp.matmul(iv, u[0:n, :])
    tmp1 = cp.arange(1, n)
    tmp2 = (n - 1) * cp.ones((N - 2 * (n - 1) - 1))
    tmp3 = cp.arange(n - 1, 0, -1)
    p = 1 / cp.concatenate((tmp1, tmp2, tmp3))
    w = cp.zeros(N)
    for j in range(N - n + 1):
        W = ((t[j + n - 1] - t[j]) ** 2) * W1 + (t[j + n - 1] - t[j]) * t[j] * W2
        for k in range(n - 1):
            w[j:j + n] = w[j:j + n] + p[j + k] * W[:, k]
    wn = w
    wn[-40:] = (w[-40]) / (N - 40) * cp.arange(N - 40, N)
    return wn


def calc_filter(name, ne):
    """tomocupy FBPFilter.calc_filter(ne): (ne//2+1,) weights, 1/ne folded in"""
    d = 0.5
    t = cp.arange(0, ne / 2 + 1) / ne
    if name == 'none':
        wfa = ne * 0.5 + t * 0
        wfa[0] *= 2
    elif name == 'ramp':
        wfa = ne * 0.5 * _wint(12, t)
    elif name == 'shepp':
        wfa = ne * 0.5 * _wint(12, t) * cp.sinc(t / (2 * d)) * (t / d <= 2)
    elif name == 'cosine':
        wfa = ne * 0.5 * _wint(12, t) * cp.cos(cp.pi * t / (2 * d)) * (t / d <= 1)
    elif name == 'cosine2':
        wfa = ne * 0.5 * _wint(12, t) * (cp.cos(cp.pi * t / (2 * d))) ** 2 * (t / d <= 1)
    elif name == 'hamming':
        wfa = ne * 0.5 * _wint(12, t) * (.54 + .46 * cp.cos(cp.pi * t / d)) * (t / d <= 1)
    elif name == 'hann':
        wfa = ne * 0.5 * _wint(12, t) * (1 + cp.cos(cp.pi * t / d)) / 2.0 * (t / d <= 1)
    elif name == 'parzen':
        wfa = ne * 0.5 * _wint(12, t) * pow(1 - t / d, 3) * (t / d <= 1)
    else:
        raise ValueError(f'unknown FBP filter {name}')
    wfa = 2 * wfa * (wfa >= 0)
    wfa[0] *= 2
    return (wfa.astype('float32') / ne).astype('float32')


def _gb(b):
    return b / 2**30


scatter_half = cp.RawKernel(r"""
// half plane of H(k) = (G(k) + conj G(-k)) / 2: v/2 at (row, kx), conj(v)/2 at (-row, -kx)
__device__ __forceinline__ int hcol_of(int c, int n) {   // column -> kx = c - n in [0, n], else -1
    return (c >= n) ? c - n : (c == 0 ? n : -1);
}
extern "C" __global__ void scatter_half(
    const float2 *__restrict__ g, float2 *f,
    const float *__restrict__ theta, int t0, int ct,
    int nsl, int zoff, int n, int m, float mu,
    int y_lo, int y_hi, int R)
{
    int tx = blockDim.x * blockIdx.x + threadIdx.x;   // detector bin
    int ty = blockIdx.y;                                // angle in chunk
    if (tx >= n || ty >= ct) return;
    float2 g0 = g[((size_t)ty * nsl + zoff) * n + tx];
    if (g0.x == 0.0f && g0.y == 0.0f) return;

    const float PI = 3.1415926535f;
    const int twon = 2 * n, nh = n + 1;
    float th = theta[t0 + ty];
    float x0 =  (tx - n / 2) / (float)n * __cosf(th);
    float y0 = -(tx - n / 2) / (float)n * __sinf(th);
    if (x0 >= 0.5f) x0 = 0.5f - 1e-5f;
    if (y0 >= 0.5f) y0 = 0.5f - 1e-5f;
    const float coeff0 = PI / (mu * (4.0f * n * n));
    const float coeff1 = -PI * PI / mu;
    const int base0 = (int)floorf(2 * n * x0) - m;
    const int base1 = (int)floorf(2 * n * y0) - m;
    const int len = 2 * m + 1;

    int hd[32], hm[32]; float wxs[32];
    for (int i0 = 0; i0 < len; i0++) {
        int c = ((n + base0 + i0) % twon + twon) % twon;
        hd[i0] = hcol_of(c, n);
        hm[i0] = hcol_of((twon - c) % twon, n);
        float w0 = (base0 + i0) / (float)twon - x0;
        wxs[i0] = 0.5f * __expf(coeff1 * w0 * w0);
    }
    for (int i1 = 0; i1 < len; i1++) {
        int row = ((n + base1 + i1) % twon + twon) % twon;
        int rowm = (twon - row) % twon;
        bool dr = (row >= y_lo && row < y_hi), mr = (rowm >= y_lo && rowm < y_hi);
        if (!dr && !mr) continue;
        float w1 = (base1 + i1) / (float)twon - y0;
        float ey = coeff0 * __expf(coeff1 * w1 * w1);
        float2 *fd = f + (size_t)(row - y_lo) * nh;
        float2 *fm = f + (size_t)(rowm - y_lo) * nh;
        for (int i0 = 0; i0 < len; i0++) {
            float w = wxs[i0] * ey;
            if (dr && hd[i0] >= 0) {
                atomicAdd(&fd[hd[i0]].x, w * g0.x);
                atomicAdd(&fd[hd[i0]].y, w * g0.y);
            }
            if (mr && hm[i0] >= 0) {
                atomicAdd(&fm[hm[i0]].x, w * g0.x);
                atomicAdd(&fm[hm[i0]].y, -w * g0.y);
            }
        }
    }
}
""", "scatter_half")


class FBP1DReal:
    """n reconstruction width (even), nproj angles, theta (nproj,) radians, center
    (axis column), filter_name as tomocupy"""

    def __init__(self, n, nproj, theta, center, filter_name='parzen', gpu_frac=0.55,
                 chunk_bytes=1 << 30, strip_bytes=512 << 20, log=None):
        self.n, self.nproj = int(n), int(nproj)
        if self.n % 2:
            raise ValueError("FBP1DReal needs an even n")
        self.theta = np.asarray(theta, dtype=np.float32)
        self.center = float(center)
        self.gpu_frac = float(gpu_frac)
        self.chunk_bytes = int(chunk_bytes)
        self.strip_bytes = int(strip_bytes)
        self.log = log
        n = self.n
        self.ne = 4 * n
        self.pad = self.ne // 2 - n // 2
        eps = 1e-3
        self.mu = float(np.float32(-math.log(eps) / (2 * n * n)))
        self.m = int(math.ceil(2 * n / math.pi * math.sqrt(
            -self.mu * math.log(eps) + (self.mu * n) ** 2 / 4)))
        if 2 * self.m + 1 > 32:
            raise ValueError(f'stencil 2m+1={2*self.m+1} exceeds kernel limit')
        self.wfilter = calc_filter(filter_name, self.ne)        # (ne/2+1,)
        self.t = cp.fft.rfftfreq(self.ne).astype('float32')
        self.theta_gpu = cp.asarray(self.theta)
        # (-1)^i sign vectors and the divphi Gaussian
        self.s_n = cp.asarray((1 - 2 * (np.arange(n) % 2)).astype(np.float32))
        self.s_2n = cp.asarray((1 - 2 * (np.arange(2 * n) % 2)).astype(np.float32))
        d = np.arange(n) / np.float64(n) - 0.5
        self.phi1 = cp.asarray(np.exp(self.mu * n * n * d * d).astype(np.float32))
        self.phi_scale = np.float32((1 - n % 4) / self.nproj)
        c = (np.arange(n) - n // 2) / np.float64(n)
        self.c2 = cp.asarray((4 * c * c).astype(np.float32))      # circle
        self.xidx = cp.asarray((np.arange(n) + 3 * n // 2) % (2 * n))   # crop of the C2R output
        self.pin = PinnedCache()
        self._pipes = {}

    def _say(self, msg):
        if self.log is not None:
            self.log.info(msg)

    def _pipe(self, name, in_shape, out_shape, in_dtype, out_dtype):
        p = self._pipes.get(name)
        if p is None or not p.matches(in_shape, out_shape, in_dtype, out_dtype):
            self._pipes[name] = None
            cp.get_default_memory_pool().free_all_blocks()
            p = StreamPipe(in_shape, out_shape, in_dtype, out_dtype)
            self._pipes[name] = p
        return p

    def backproject(self, sino, sht, out, after_filter=None):
        """sino (nproj, 1 or nsl, n) -> out[z]; passed as a one-element list it is freed
        right after filtering, and after_filter() is called then"""
        if isinstance(sino, list):
            sino = sino.pop()
        sht = np.asarray(sht, dtype=np.float32).ravel()
        nsl = sht.size
        nz_in = sino.shape[1]
        if nz_in not in (1, nsl):
            raise ValueError(f'sino has {nz_in} slices for {nsl} shifts')
        sino_c = self.pin.get('sino_c', (self.nproj, nsl, self.n), np.complex64)
        self._stage_filter_real(sino, sht, nsl, sino_c)
        del sino                         # the rest works on sino_c only
        if after_filter is not None:
            after_filter()
        free = cp.cuda.runtime.memGetInfo()[0] + \
            cp.get_default_memory_pool().free_bytes()
        budget = int(self.gpu_frac * free)
        nh = self.n + 1
        grid_bytes = 2 * self.n * nh * 8
        for z in range(nsl):
            if grid_bytes <= budget:
                self._resident_half(sino_c, nsl, z, out)
            else:
                rows = max(64, budget // (nh * 8))
                self._banded_half(sino_c, nsl, z, out, rows)

    def _stage_filter_real(self, sino, sht, nsl, sino_c):
        """row z of sino_c = (-1)^x FFT_x of the filtered slice z"""
        n, ne, pad = self.n, self.ne, self.pad
        nz_in, win = sino.shape[1], sino.shape[2]
        per_angle = nsl * ne * 4 * 3 + nsl * n * 8 * 4
        ct = int(max(1, min(self.nproj, self.chunk_bytes // per_angle)))
        nchunk = -(-self.nproj // ct)
        w = self.wfilter * cp.exp(-2 * cp.complex64(cp.pi * 1j) * (
            -self.center + cp.asarray(sht)[:, None] + n / 2) * self.t)
        w = w.astype(cp.complex64)
        tmp = cp.empty((nsl, ct, ne), dtype=cp.float32)
        if win != n:
            raise ValueError(f'sinogram width {win} != n={n}')
        scale = np.float32(4.0 / n)

        def compute(k, in_gpu, out_gpu):
            t0 = k * ct
            kk = min(ct, self.nproj - t0)
            x = cp.ascontiguousarray(in_gpu[:kk].transpose(1, 0, 2))
            if x.shape[0] == 1 and nsl > 1:
                x = cp.broadcast_to(x, (nsl,) + x.shape[1:])
            tb = tmp[:, :kk]
            tb[:, :, pad:pad + n] = x
            tb[:, :, :pad] = x[:, :, :1]
            tb[:, :, pad + n:] = x[:, :, -1:]
            spec = cp.fft.rfft(tb, axis=-1)
            spec *= w[:, None, :]
            y = cp.fft.irfft(spec, n=ne, axis=-1, norm='forward')
            del spec
            g = (y[:, :, pad:pad + n] * self.s_n).astype(cp.complex64)
            del y
            g = cp.fft.fft(g, axis=-1)
            g *= self.s_n * scale
            out_gpu[:kk] = g.transpose(1, 0, 2)

        if isinstance(sino, cp.ndarray):
            o = cp.empty((ct, nsl, n), dtype=cp.complex64)
            for k in range(nchunk):
                t0 = k * ct
                kk = min(ct, self.nproj - t0)
                compute(k, sino[t0:t0 + kk], o)
                o[:kk].get(out=sino_c[t0:t0 + kk])
            return
        pipe = self._pipe('Fr', (ct, nz_in, win), (ct, nsl, n),
                          np.float32, np.complex64)

        def load(k, dst):
            t0 = k * ct
            kk = min(ct, self.nproj - t0)
            dst[:kk] = sino[t0:t0 + kk]

        def store(k, src):
            t0 = k * ct
            kk = min(ct, self.nproj - t0)
            sino_c[t0:t0 + kk] = src[:kk]

        pipe.run(load, compute, store, nchunk)

    def _scatter_half(self, sino_c, nsl, z, band_gpu, y_lo, y_hi):
        n, nproj = self.n, self.nproj
        cs = int(max(1, min(nproj, 65535, (256 << 20) // (nsl * n * 8))))
        nchunk = -(-nproj // cs)
        R = band_gpu.shape[0]
        pipe = H2DPipe((cs, nsl, n), np.complex64)
        block = 256
        gridx = -(-n // block)

        def src(k):
            return sino_c[k * cs:min((k + 1) * cs, nproj)]

        def compute(k, g):
            ct = g.shape[0]
            scatter_half((gridx, ct, 1), (block, 1, 1),
                         (g, band_gpu, self.theta_gpu, np.int32(k * cs),
                          np.int32(ct), np.int32(nsl), np.int32(z), np.int32(n),
                          np.int32(self.m), np.float32(self.mu),
                          np.int32(y_lo), np.int32(y_hi), np.int32(R)))

        pipe.run(src, compute, nchunk)

    def _finish_rows_real(self, blk, r0):
        """(kr, n+1) y-transformed half-grid rows from r0 -> (kr, n) float32 slice rows"""
        n = self.n
        kr = blk.shape[0]
        r = cp.fft.irfft(blk, n=2 * n, axis=-1, norm='forward')     # (kr, 2n)
        b = r[:, self.xidx]
        phi = (self.phi1[r0:r0 + kr, None] * self.phi1[None, :]) * self.phi_scale
        phi *= (self.c2[r0:r0 + kr, None] + self.c2[None, :]) < 1
        return (b * phi).astype(cp.float32)

    def _ytransform(self, a):
        b = a * self.s_2n[:, None]
        b = cp.fft.ifft(b, axis=0, norm='forward')
        b *= self.s_2n[:, None]
        return b

    def _resident_half(self, sino_c, nsl, z, out):
        n = self.n
        twon, nh = 2 * n, n + 1
        r_lo = n // 2 + 1
        fde = cp.zeros((twon, nh), dtype=cp.complex64)
        self._scatter_half(sino_c, nsl, z, fde, 0, twon)
        cx = int(max(1, min(nh, self.strip_bytes // (twon * 8))))
        for x0 in range(0, nh, cx):
            x1 = min(x0 + cx, nh)
            fde[r_lo:r_lo + n, x0:x1] = self._ytransform(fde[:, x0:x1])[r_lo:r_lo + n]
        cr = int(max(1, min(n, self.strip_bytes // (nh * 8))))
        stg = [alloc_pinned((cr * n,), np.float32) for _ in range(2)]
        s_d2h = cp.cuda.Stream(non_blocking=True)
        evt, pend, keep, view = [None, None], [None, None], [None, None], [None, None]

        def flush(j):
            if evt[j] is None:
                return
            evt[j].synchronize()
            r0, kr = pend[j]
            out[z, r0:r0 + kr] = view[j]
            evt[j] = keep[j] = None

        for i, r0 in enumerate(range(0, n, cr)):
            kr = min(cr, n - r0)
            j = i % 2
            flush(j)
            res = self._finish_rows_real(fde[r_lo + r0:r_lo + r0 + kr], r0)
            e0 = cp.cuda.Event(); e0.record()
            view[j] = stg[j][:kr * n].reshape(kr, n)
            with s_d2h:
                s_d2h.wait_event(e0)
                res.get(out=view[j], stream=s_d2h, blocking=False)
                e = cp.cuda.Event(); e.record(s_d2h)
            evt[j], pend[j], keep[j] = e, (r0, kr), res
        flush(0); flush(1)
        del fde
        cp.get_default_memory_pool().free_all_blocks()

    def _banded_half(self, sino_c, nsl, z, out, rows):
        n = self.n
        twon, nh = 2 * n, n + 1
        r_lo = n // 2 + 1
        R = int(min(rows, twon))
        bands = [(y0, min(y0 + R, twon)) for y0 in range(0, twon, R)]
        self._say(f'FBP1DReal: half grid {_gb(twon * nh * 8):.1f} GB in host memory, '
                  f'{len(bands)} bands of {R} rows')
        # one fixed pinned half grid; bands are views into it
        full = self.pin.get('hfde', (twon, nh), np.complex64)
        fde_h = [full[y0:y1] for y0, y1 in bands]
        band_gpu = cp.empty((R, nh), dtype=cp.complex64)
        for b, (y0, y1) in enumerate(bands):
            bg = band_gpu[:y1 - y0]
            bg.fill(0)
            self._scatter_half(sino_c, nsl, z, bg, y0, y1)
            bg.get(out=fde_h[b])
        del band_gpu
        cp.get_default_memory_pool().free_all_blocks()

        # y and x passes copy directly between the GPU, the pinned half grid and out
        rt = cp.cuda.runtime
        fp = full.ctypes.data
        outz = out[z]
        if outz.dtype != np.float32 or not outz.flags.c_contiguous:
            raise ValueError('out[z] must be a C-contiguous float32 (n, n) array')
        op = outz.ctypes.data
        if getattr(self, '_dsize', None) is None:     # strip sizes: fixed after the first slice
            free = rt.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
            budget = int(self.gpu_frac * free)
            self._dsize = (int(np.clip(budget // (8 * twon * 8), 64, min(nh, 4096))),
                           int(np.clip(budget // (8 * nh * 8), 16, min(n, 4096))))
        cx, cr = self._dsize

        def h2d_y(k, gi, st):
            x0 = k * cx
            kx = min(cx, nh - x0)
            rt.memcpy2DAsync(gi.data.ptr, cx * 8, fp + x0 * 8, nh * 8, kx * 8, twon,
                             rt.memcpyHostToDevice, st.ptr)

        def cp_y(k, a, o):
            o[...] = self._ytransform(a)[r_lo:r_lo + n]

        def d2h_y(k, go, st):
            x0 = k * cx
            kx = min(cx, nh - x0)
            rt.memcpy2DAsync(fp + (r_lo * nh + x0) * 8, nh * 8, go.data.ptr, cx * 8, kx * 8, n,
                             rt.memcpyDeviceToHost, st.ptr)

        self._direct_run('Yd', -(-nh // cx), (twon, cx), (n, cx), np.complex64, np.complex64,
                         h2d_y, cp_y, d2h_y)

        def h2d_x(k, gi, st):
            r0 = k * cr
            kr = min(cr, n - r0)
            rt.memcpyAsync(gi.data.ptr, fp + (r_lo + r0) * nh * 8, kr * nh * 8,
                           rt.memcpyHostToDevice, st.ptr)

        def cp_x(k, a, o):
            r0 = k * cr
            kr = min(cr, n - r0)
            o[:kr] = self._finish_rows_real(a[:kr], r0)

        def d2h_x(k, go, st):
            r0 = k * cr
            kr = min(cr, n - r0)
            rt.memcpyAsync(op + r0 * n * 4, go.data.ptr, kr * n * 4,
                           rt.memcpyDeviceToHost, st.ptr)

        self._direct_run('Xd', -(-n // cr), (cr, nh), (cr, n), np.complex64, np.float32,
                         h2d_x, cp_x, d2h_x)

    def _direct_run(self, name, n_iter, in_shape, out_shape, in_dtype, out_dtype,
                    h2d, compute, d2h):
        """3-stream h2d / compute / d2h pipeline between pinned memory and two GPU
        buffers a side, ordered by events"""
        if not hasattr(self, '_direct'):
            self._direct = {}
            self._dstreams = [cp.cuda.Stream(non_blocking=True) for _ in range(3)]
        key = (tuple(in_shape), tuple(out_shape), np.dtype(in_dtype).str, np.dtype(out_dtype).str)
        bufs = self._direct.get(name)
        if bufs is None or bufs[0] != key:
            self._direct[name] = None
            cp.get_default_memory_pool().free_all_blocks()
            bufs = (key, [cp.empty(in_shape, dtype=in_dtype) for _ in range(2)],
                    [cp.empty(out_shape, dtype=out_dtype) for _ in range(2)])
            self._direct[name] = bufs
        _, gin, gout = bufs
        s_in, s_c, s_out = self._dstreams
        e_in, e_c, e_out = ([cp.cuda.Event(disable_timing=True) for _ in range(2)]
                            for _ in range(3))
        cp.cuda.get_current_stream().synchronize()   # non-blocking streams: finish prior work first
        for k in range(n_iter):
            b = k % 2
            if k >= 2:
                s_in.wait_event(e_c[b])          # compute k-2 is done with gin[b]
            h2d(k, gin[b], s_in)
            e_in[b].record(s_in)
            s_c.wait_event(e_in[b])
            if k >= 2:
                s_c.wait_event(e_out[b])         # copy-out k-2 is done with gout[b]
            with s_c:
                compute(k, gin[b], gout[b])
            e_c[b].record(s_c)
            s_out.wait_event(e_c[b])
            d2h(k, gout[b], s_out)
            e_out[b].record(s_out)
        s_in.synchronize()
        s_c.synchronize()
        s_out.synchronize()
