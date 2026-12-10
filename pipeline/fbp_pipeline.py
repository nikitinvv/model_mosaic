"""Pinned host buffers and the double-buffered H2D / compute / D2H pipelines."""
from __future__ import annotations

import cupy as cp
import numpy as np


def alloc_pinned(shape, dtype):
    """A pinned host ndarray (through cupy's pinned allocator)."""
    dtp = np.dtype(dtype)
    n = int(np.prod(shape))
    mem = cp.cuda.alloc_pinned_memory(max(n, 1) * dtp.itemsize)
    return np.frombuffer(mem, dtp, n).reshape(shape)


class PinnedCache:
    """grow-only named pinned buffers, reused between calls"""

    def __init__(self):
        self._bufs = {}

    def get(self, name, shape, dtype):
        dtp = np.dtype(dtype)
        n = int(np.prod(shape))
        need = n * dtp.itemsize
        b = self._bufs.get(name)
        if b is None or b.nbytes < need:
            b = alloc_pinned((max(need, 1),), np.uint8)
            self._bufs[name] = b
        return np.frombuffer(b, dtp, n).reshape(shape)

    def clear(self):
        self._bufs = {}


class StreamPipe:
    """3-stream H2D / compute / D2H pipeline, two buffers a side; tail chunks may be
    shorter (callbacks use the leading part of the full-size buffers)"""

    def __init__(self, in_shape, out_shape, in_dtype, out_dtype):
        self.in_shape, self.out_shape = tuple(in_shape), tuple(out_shape)
        self.in_dtype, self.out_dtype = np.dtype(in_dtype), np.dtype(out_dtype)
        self.in_pin = [alloc_pinned(in_shape, in_dtype) for _ in range(2)]
        self.out_pin = [alloc_pinned(out_shape, out_dtype) for _ in range(2)]
        self.in_gpu = [cp.empty(in_shape, dtype=in_dtype) for _ in range(2)]
        self.out_gpu = [cp.empty(out_shape, dtype=out_dtype) for _ in range(2)]
        self.s_h2d = cp.cuda.Stream(non_blocking=True)
        self.s_comp = cp.cuda.Stream(non_blocking=True)
        self.s_d2h = cp.cuda.Stream(non_blocking=True)
        self.h2d_evt = [cp.cuda.Event() for _ in range(2)]
        self.comp_evt = [cp.cuda.Event() for _ in range(2)]
        self.d2h_evt = [cp.cuda.Event() for _ in range(2)]

    def matches(self, in_shape, out_shape, in_dtype, out_dtype):
        return (self.in_shape == tuple(in_shape)
                and self.out_shape == tuple(out_shape)
                and self.in_dtype == np.dtype(in_dtype)
                and self.out_dtype == np.dtype(out_dtype))

    def run(self, load, compute, store, n_iter):
        """load(k, dst_pinned); compute(k, in_gpu, out_gpu) runs on the
        compute stream; store(k, src_pinned)."""
        cp.cuda.get_current_stream().synchronize()   # non-blocking streams: finish prior work first
        for k in range(n_iter + 3):
            b = k % 2
            if k < n_iter:
                if k >= 2:                       # the H2D copy of k-2 may still read in_pin[b]
                    self.h2d_evt[b].synchronize()
                load(k, self.in_pin[b])
                with self.s_h2d:
                    if k >= 2:
                        self.s_h2d.wait_event(self.comp_evt[b])
                    self.in_gpu[b].set(self.in_pin[b], stream=self.s_h2d)
                    self.h2d_evt[b].record(self.s_h2d)
            if 0 < k <= n_iter:
                j = (k - 1) % 2
                with self.s_comp:
                    self.s_comp.wait_event(self.h2d_evt[j])
                    if k >= 3:
                        self.s_comp.wait_event(self.d2h_evt[j])
                    compute(k - 1, self.in_gpu[j], self.out_gpu[j])
                    self.comp_evt[j].record(self.s_comp)
            if 1 < k <= n_iter + 1:
                j = (k - 2) % 2
                with self.s_d2h:
                    self.s_d2h.wait_event(self.comp_evt[j])
                    self.out_gpu[j].get(out=self.out_pin[j],
                                        stream=self.s_d2h, blocking=False)
                    self.d2h_evt[j].record(self.s_d2h)
            if 2 < k <= n_iter + 2:
                j = (k - 3) % 2
                self.d2h_evt[j].synchronize()
                store(k - 3, self.out_pin[j])
        self.s_h2d.synchronize()
        self.s_comp.synchronize()
        self.s_d2h.synchronize()


class H2DPipe:
    """2-stage H2D || compute pipeline into a GPU-resident accumulator: src(k) is
    copied into a ping-pong GPU buffer while the previous chunk computes"""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)
        self.buf = [cp.empty(shape, dtype=dtype) for _ in range(2)]
        self.s_h2d = cp.cuda.Stream(non_blocking=True)
        self.s_comp = cp.cuda.Stream(non_blocking=True)
        self.h2d_evt = [cp.cuda.Event() for _ in range(2)]
        self.comp_evt = [cp.cuda.Event() for _ in range(2)]

    def run(self, src, compute, n_iter):
        """src(k) -> host array of shape <= self.shape (leading axis may be
        short); compute(k, gpu_view) runs on s_comp."""
        views = [None, None]
        cp.cuda.get_current_stream().synchronize()   # e.g. the accumulator's zeroing
        for k in range(n_iter + 1):
            b = k % 2
            if k < n_iter:
                h = src(k)
                with self.s_h2d:
                    if k >= 2:
                        self.s_h2d.wait_event(self.comp_evt[b])
                    v = self.buf[b][:h.shape[0]]
                    v.set(h, stream=self.s_h2d)
                    views[b] = v
                    self.h2d_evt[b].record(self.s_h2d)
            if k > 0:
                j = (k - 1) % 2
                with self.s_comp:
                    self.s_comp.wait_event(self.h2d_evt[j])
                    compute(k - 1, views[j])
                    self.comp_evt[j].record(self.s_comp)
        self.s_h2d.synchronize()
        self.s_comp.synchronize()
