"""HDF5 layouts read by rank 0 and broadcast (preload), and raw pread/pwrite:
FrameRows (rows of (n, H, W) frames) and Writer."""
import os
import subprocess
import time

import h5py
import numpy as np


def wide_stripe(path):
    """new empty file striped over all Lustre storage servers (no-op without lfs);
    h5py "w" keeps the layout when it truncates the file"""
    if not os.path.exists(path):
        try:
            subprocess.run(["lfs", "setstripe", "-c", "-1", "-S", "16M", path],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError:
            pass


def retry(fn, *args, tries=30, wait=2.0, **kw):
    """fn(*args) retried on OSError (a file just written on another node can
    briefly look truncated)"""
    for i in range(tries):
        try:
            return fn(*args, **kw)
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)


_CACHE = {}        # (path, name) -> layout


def _read_layout(path, names):
    out = {}
    with h5py.File(path, "r") as f:
        for n in names:
            if n not in f:
                out[n] = None
                continue
            d = f[n]
            info = dict(shape=tuple(d.shape), dtype=d.dtype.str, chunks=d.chunks, offset=None)
            if d.chunks is None:
                try:
                    info["offset"] = int(d.id.get_offset())
                except Exception:
                    pass
            else:
                off = {}

                def cb(ci):
                    if ci.filter_mask == 0 and ci.byte_offset is not None:
                        off[int(ci.chunk_offset[0])] = int(ci.byte_offset)
                d.id.chunk_iter(cb)
                info["chunk_offsets"] = [off.get(i) for i in range(0, d.shape[0], d.chunks[0])]
            out[n] = info
    return out


def layout(path, names):
    """{name: dict(shape, dtype, chunks, offset[, chunk_offsets])} (cached)"""
    miss = [n for n in names if (path, n) not in _CACHE]
    if miss:
        got = retry(_read_layout, path, miss)
        for n in miss:
            _CACHE[(path, n)] = got[n]
    return {n: _CACHE[(path, n)] for n in names}


def preload(comm, layout_=()):
    """rank 0 of comm reads the (path, name) layouts, all ranks cache them"""
    got, err = None, None
    if comm.rank == 0:
        try:
            for path, name in layout_:
                layout(path, [name])
            got = {k: _CACHE[k] for k in layout_}
        except BaseException as e:      # every rank must leave the bcast
            err = f"{type(e).__name__}: {e}"
    got, err = comm.bcast((got, err), root=0)
    if err:
        raise SystemExit(f"preload on rank 0 failed: {err}")
    _CACHE.update(got)


class _Raw:
    def __init__(self, path, write=False):
        self.path = path
        self.fd = os.open(path, os.O_RDWR if write else os.O_RDONLY)

    def read_into(self, off, buf):
        mv = memoryview(buf).cast("B")
        got = 0
        while got < len(mv):
            n = os.preadv(self.fd, [mv[got:]], off + got)
            if n <= 0:
                raise IOError(f"{self.path}: short read at {off + got}")
            got += n

    def close(self):
        os.close(self.fd)


class FrameRows:
    def __init__(self, path, dset="exchange/data", pool=None):
        L = layout(path, [dset])[dset]
        if L is None:
            raise SystemExit(f"{path}: no {dset}")
        self.n, self.H, self.W = L["shape"]
        self.dtype = np.dtype(L["dtype"])
        self.row = self.W * self.dtype.itemsize
        if L["chunks"] is None:
            if L["offset"] is None:
                raise SystemExit(f"{path}:{dset} not allocated")
            self.off = [L["offset"] + i * self.H * self.row for i in range(self.n)]
        else:
            if tuple(L["chunks"]) != (1, self.H, self.W):
                raise SystemExit(f"{path}:{dset}: chunks {L['chunks']}, need (1, H, W)")
            self.off = L["chunk_offsets"]
            if any(o is None for o in self.off):
                raise SystemExit(f"{path}:{dset}: missing or filtered chunks")
        self.raw = _Raw(path)
        self.pool = pool

    def read(self, lo, hi, frames=None):
        frames = range(self.n) if frames is None else frames
        out = np.empty((len(frames), hi - lo, self.W), self.dtype)

        def one(q):
            self.raw.read_into(self.off[frames[q]] + lo * self.row, out[q])
        if self.pool is not None:
            list(self.pool.map(one, range(len(frames)), chunksize=64))
        else:
            for q in range(len(frames)):
                one(q)
        return out

    def close(self):
        self.raw.close()


class Writer(_Raw):
    def __init__(self, path):
        super().__init__(path, write=True)

    def pwrite(self, off, buf):
        mv = memoryview(np.ascontiguousarray(buf)).cast("B")
        pos = 0
        while pos < len(mv):
            pos += os.pwrite(self.fd, mv[pos:], off + pos)

    def fsync(self):
        os.fdatasync(self.fd)
