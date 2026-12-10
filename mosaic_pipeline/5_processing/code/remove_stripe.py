#!/usr/bin/env python
# -*- coding: utf-8 -*-

# *************************************************************************** #
#                  Copyright © 2022, UChicago Argonne, LLC                    #
#                           All Rights Reserved                               #
#                         Software Name: Tomocupy                             #
#                     By: Argonne National Laboratory                         #
#                                                                             #
#                           OPEN SOURCE LICENSE                               #
#                                                                             #
# Redistribution and use in source and binary forms, with or without          #
# modification, are permitted provided that the following conditions are met: #
#                                                                             #
# 1. Redistributions of source code must retain the above copyright notice,   #
#    this list of conditions and the following disclaimer.                    #
# 2. Redistributions in binary form must reproduce the above copyright        #
#    notice, this list of conditions and the following disclaimer in the      #
#    documentation and/or other materials provided with the distribution.     #
# 3. Neither the name of the copyright holder nor the names of its            #
#    contributors may be used to endorse or promote products derived          #
#    from this software without specific prior written permission.            #
#                                                                             #
#                                                                             #
# *************************************************************************** #
#                               DISCLAIMER                                    #
#                                                                             #
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS         #
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT           #
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS           #
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT    #
# HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,      #
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED    #
# TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR      #
# PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF      #
# LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING        #
# NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS          #
# SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.                #
# *************************************************************************** #

import cupy as cp
try:
    import pywt
except ImportError:
    pywt = None
from functools import lru_cache

__all__ = ['remove_stripe_fw']

# Wavelet-FFT ring removal (Muench et al.), filter banks adapted from pytorch_wavelets.
# Each filter bank is one kernel (one thread per output sample, symmetric padding inline).

# pywt 'symmetric' half-sample reflection of t into [0, N), also for pads wider than N
_REFLECT = r'''
    if (t < 0 || t >= N) {
        int p = 2 * N;
        int m = t % p;
        if (m < 0) m += p;
        t = (m < N) ? m : (p - 1 - m);
    }
'''

_afb_row = cp.ElementwiseKernel(
    'raw float32 x, raw float32 h0, raw float32 h1, '
    'int32 L, int32 N, int32 OS, int32 M1, int32 H',
    'raw float32 out',
    '''
    int o   = i % OS;
    int bch = i / OS;                   // (b*C + c)*H + h
    int h   = bch % H;
    long long base = (long long)bch * N;

    int t0 = 2 * o - M1;
    float a = 0.f, b = 0.f;
    if (t0 >= 0 && t0 + L <= N) {       // interior: no reflection needed
        for (int j = 0; j < L; ++j) {
            float v = x[base + t0 + j];
            a += h0[j] * v;  b += h1[j] * v;
        }
    } else {
        for (int j = 0; j < L; ++j) {
            int t = t0 + j;
''' + _REFLECT + '''
            float v = x[base + t];
            a += h0[j] * v;  b += h1[j] * v;
        }
    }
    long long ob = ((long long)(bch / H) * 2 * H + h) * OS + o;
    out[ob]                     = a;    // lowpass
    out[ob + (long long)H * OS] = b;    // highpass
    ''', 'afb_row')

_afb_col = cp.ElementwiseKernel(
    'raw float32 x, raw float32 h0, raw float32 h1, '
    'int32 L, int32 N, int32 OS, int32 M1, int32 W',
    'raw float32 out',
    '''
    int w  = i % W;                     // fastest axis, so loads coalesce
    int r  = i / W;
    int o  = r % OS;
    long long bc = r / OS;              // b*C + c
    long long base = bc * (long long)N * W + w;

    int t0 = 2 * o - M1;
    float a = 0.f, b = 0.f;
    if (t0 >= 0 && t0 + L <= N) {
        for (int j = 0; j < L; ++j) {
            float v = x[base + (long long)(t0 + j) * W];
            a += h0[j] * v;  b += h1[j] * v;
        }
    } else {
        for (int j = 0; j < L; ++j) {
            int t = t0 + j;
''' + _REFLECT + '''
            float v = x[base + (long long)t * W];
            a += h0[j] * v;  b += h1[j] * v;
        }
    }
    long long ob = (bc * 2 * OS + o) * W + w;
    out[ob]                     = a;
    out[ob + (long long)OS * W] = b;
    ''', 'afb_col')


def afb1d(x, h0, h1='zero', dim=-1):
    """1D analysis filter bank (stride-2 convolution along dim); channels [lo_0, hi_0, ...]"""
    C = x.shape[1]
    d = dim % 4
    N = x.shape[d]
    h0f = cp.ascontiguousarray(h0.ravel(), dtype='float32')
    h1f = cp.ascontiguousarray(h1.ravel(), dtype='float32')
    L = int(h0f.size)
    outsize = pywt.dwt_coeff_len(N, L, mode='symmetric')
    # left pad width (the kernel never reads past the taps it needs)
    m1 = (2 * (outsize - 1) - N + L) // 2
    x = cp.ascontiguousarray(x, dtype='float32')
    B = x.shape[0]
    if d == 3:  # row direction: stride-2 along axis 3
        H = x.shape[2]
        out = cp.empty((B, C, 2, H, outsize), dtype='float32')
        _afb_row(x, h0f, h1f, L, N, outsize, m1, H, out,
                 size=B * C * H * outsize)
    else:  # col direction: stride-2 along axis 2
        W = x.shape[3]
        out = cp.empty((B, C, 2, outsize, W), dtype='float32')
        _afb_col(x, h0f, h1f, L, N, outsize, m1, W, out,
                 size=B * C * outsize * W)
    return out.reshape(B, 2*C, *out.shape[3:])


# synthesis as a gather: out[q] = sum_{j = q mod 2} g0[j] lo[(q-j)/2] + g1[j] hi[(q-j)/2],
# only for the q kept after the trim
_sfb_row = cp.ElementwiseKernel(
    'raw float32 lo, raw float32 hi, raw float32 g0, raw float32 g1, '
    'int32 L, int32 W, int32 OW',
    'float32 out',
    '''
    int q = i % OW + L - 2;
    long long base = (long long)(i / OW) * W;
    float a = 0.f;
    for (int j = q & 1; j < L; j += 2) {
        int w = (q - j) >> 1;
        if (w >= 0 && w < W) a += g0[j] * lo[base + w] + g1[j] * hi[base + w];
    }
    out = a;
    ''', 'sfb_row')

_sfb_col = cp.ElementwiseKernel(
    'raw float32 lo, raw float32 hi, raw float32 g0, raw float32 g1, '
    'int32 L, int32 H, int32 OH, int32 W',
    'float32 out',
    '''
    int w = i % W;
    int r = i / W;
    int q = r % OH + L - 2;
    long long base = (long long)(r / OH) * H * W + w;
    float a = 0.f;
    for (int j = q & 1; j < L; j += 2) {
        int h = (q - j) >> 1;
        if (h >= 0 && h < H)
            a += g0[j] * lo[base + (long long)h * W]
               + g1[j] * hi[base + (long long)h * W];
    }
    out = a;
    ''', 'sfb_col')


def sfb1d(lo, hi, g0, g1='zero', dim=-1):
    """1D synthesis filter bank: upsample by 2 along dim and filter."""
    C = lo.shape[1]
    d = dim % 4
    g0f = cp.ascontiguousarray(g0.ravel(), dtype='float32')
    g1f = cp.ascontiguousarray(g1.ravel(), dtype='float32')
    L = int(g0f.size)
    B = lo.shape[0]
    lo = cp.ascontiguousarray(lo, dtype='float32')
    hi = cp.ascontiguousarray(hi, dtype='float32')
    H, W = lo.shape[2], lo.shape[3]
    if d == 3:  # row direction: stride (1, 2)
        ow = (W - 1) * 2 + L - 2 * (L - 2)
        out = cp.empty((B, C, H, ow), dtype='float32')
        _sfb_row(lo, hi, g0f, g1f, L, W, ow, out)
    else:  # col direction: stride (2, 1)
        oh = (H - 1) * 2 + L - 2 * (L - 2)
        out = cp.empty((B, C, oh, W), dtype='float32')
        _sfb_col(lo, hi, g0f, g1f, L, H, oh, W, out)
    return out

class DWTForward():
    """one level of the 2-D DWT"""

    def __init__(self, wave='db1'):
        super().__init__()

        if pywt is None:
            raise ImportError("PyWavelets (pywt) is needed for the fw ring filter: add "
                              "marmoset_s4_alcf/pylib to PYTHONPATH (pip install --target)")
        wave = pywt.Wavelet(wave)
        h0_col, h1_col = wave.dec_lo, wave.dec_hi
        h0_row, h1_row = h0_col, h1_col

        self.h0_col = cp.array(h0_col).astype('float32')[
            ::-1].reshape((1, 1, -1, 1))
        self.h1_col = cp.array(h1_col).astype('float32')[
            ::-1].reshape((1, 1, -1, 1))
        self.h0_row = cp.array(h0_row).astype('float32')[
            ::-1].reshape((1, 1, 1, -1))
        self.h1_row = cp.array(h1_row).astype('float32')[
            ::-1].reshape((1, 1, 1, -1))

    def apply(self, x):
        """x (N, C, H, W) -> (yl, yh): lowpass and the LH/HL/HH bands"""
        y = afb1d(afb1d(x, self.h0_row, self.h1_row, dim=3),
                  self.h0_col, self.h1_col, dim=2)
        s = y.shape
        y = y.reshape(s[0], -1, 4, s[-2], s[-1])
        x = cp.ascontiguousarray(y[:, :, 0])
        yh = cp.ascontiguousarray(y[:, :, 1:])
        return x, yh

class DWTInverse():
    """one level of the inverse 2-D DWT"""

    def __init__(self, wave='db1'):
        super().__init__()
        if pywt is None:
            raise ImportError("PyWavelets (pywt) is needed for the fw ring filter: add "
                              "marmoset_s4_alcf/pylib to PYTHONPATH (pip install --target)")
        wave = pywt.Wavelet(wave)
        g0_col, g1_col = wave.rec_lo, wave.rec_hi
        g0_row, g1_row = g0_col, g1_col
        # Prepare the filters
        self.g0_col = cp.array(g0_col).astype('float32').reshape((1, 1, -1, 1))
        self.g1_col = cp.array(g1_col).astype('float32').reshape((1, 1, -1, 1))
        self.g0_row = cp.array(g0_row).astype('float32').reshape((1, 1, 1, -1))
        self.g1_row = cp.array(g1_row).astype('float32').reshape((1, 1, 1, -1))

    def apply(self, coeffs):
        """(yl, yh) as DWTForward returns -> (N, C, H, W)"""
        yl, yh = coeffs
        # the two column syntheses as one C=2 call
        lo_hi = sfb1d(cp.concatenate([yl,        yh[:, :, 1]], axis=1),
                      cp.concatenate([yh[:, :, 0], yh[:, :, 2]], axis=1),
                      self.g0_col, self.g1_col, dim=2)   # [B, 2, H, W']
        yl = sfb1d(lo_hi[:, :1], lo_hi[:, 1:], self.g0_row, self.g1_row, dim=3)
        return yl

# cached device arrays: the device is part of the key
@lru_cache(maxsize=64)
def _fw_damp_dev(my, sigma, device):
    myr = my // 2 + 1
    y_hat = cp.fft.ifftshift((cp.arange(-my, my, 2) + 1) / 2)[:myr]
    return -cp.expm1(-y_hat**2 / (2 * sigma**2))


def _fw_damp(my, sigma):
    """Muench damping profile for a band of my angles, as an rfft mask (cached)"""
    return _fw_damp_dev(my, sigma, cp.cuda.runtime.getDevice())


@lru_cache(maxsize=16)
def _fw_transforms_dev(wname, device):
    return DWTForward(wave=wname), DWTInverse(wave=wname)


def _fw_transforms(wname):
    """the filter banks for a wavelet (shared: they hold only the taps)"""
    return _fw_transforms_dev(wname, cp.cuda.runtime.getDevice())


def remove_stripe_fw(data, sigma, wname, level, chunk_bytes=256 * 2**20):
    """Remove stripes from data (nproj, nz, ni) in place, in groups of slices of at most
    chunk_bytes padded input (bounds the pyramid's memory)."""

    [nproj, nz, ni] = data.shape
    nproj_pad = nproj + nproj // 8
    nzc = max(1, min(nz, chunk_bytes // (nproj_pad * ni * 4)))
    for z0 in range(0, nz, nzc):
        z1 = min(z0 + nzc, nz)
        data[:, z0:z1] = _remove_stripe_fw_chunk(
            data[:, z0:z1], sigma, wname, level)
    return data


def _remove_stripe_fw_chunk(data, sigma, wname, level):
    """wavelet-FFT stripe removal for one group of slices; returns float32"""

    [nproj, nz, ni] = data.shape

    nproj_pad = nproj + nproj // 8

    xfm, ifm = _fw_transforms(wname)

    # Wavelet decomposition.
    cc = []
    sli = cp.zeros([nz, 1, nproj_pad, ni], dtype='float32')

    sli[:, 0, (nproj_pad - nproj)//2:(nproj_pad + nproj) //
        2] = data.astype('float32', copy=False).swapaxes(0, 1)
    for k in range(level):
        sli, c = xfm.apply(sli)
        cc.append(c)
        # damp the vertical band along angles
        band = cc[k][:, 0, 1]
        _, my, mx = band.shape
        fcV = cp.fft.rfft(band, axis=1)          # [nz, my//2+1, mx]
        fcV *= _fw_damp(my, float(sigma))[:, None]
        cc[k][:, 0, 1] = cp.fft.irfft(fcV, my, axis=1)  # always real
        del fcV

    # reconstruction, freeing each level once used
    while cc:
        c = cc.pop()
        shape0 = c[0, 0, 1].shape
        sli = sli[:, :, :shape0[0], :shape0[1]]
        sli = ifm.apply((sli, c))
        del c

    return sli[:, 0, (nproj_pad - nproj)//2:(nproj_pad + nproj) //
               2, :ni].swapaxes(0, 1)
