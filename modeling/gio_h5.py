"""File access that works the same locally and through gio (I/O forwarding to
/gdata over the tomo4 + tomdet bridges, see gio/gio.py).

Under gio/run.py (gio active on a compute rank) the files are not visible:
layouts/offsets come from the I/O servers once (gio.call("meta:...")) and the
bytes move with gio.RemoteFile, cut into stripes spread over all servers.
Otherwise plain h5py / os.pread / os.pwrite on the path.

  FrameRows(path, dset)   (n, H, W) dataset, uncompressed, chunks (1, H, W) or
                          contiguous: .read(lo, hi) rows of every frame,
                          .frame(i) one whole frame
  Contig(path, name)      contiguous dataset: .read() all, .rows(prefix, r0, r1)
                          = d[prefix..., r0:r1, ...] for a slice of axis len(prefix),
                          .block(i) = d[i] (whole leading-index block)
  Writer(path)            .pwrite(offset, array), .fsync(), .close()
  header(path, dset, extra), attrs(path, name)
"""
import os
import sys

import h5py
import numpy as np

_gio = sys.modules.get("gio")
REMOTE = bool(_gio is not None and _gio.active())


def rank_size():
    """compute-rank number and count (gio's compute communicator if active)."""
    if REMOTE:
        return _gio.COMM.Get_rank(), _gio.COMM.Get_size()
    return (int(os.environ.get("OMPI_COMM_WORLD_RANK", 0)),
            int(os.environ.get("OMPI_COMM_WORLD_SIZE", 1)))


def _layout(path, names):
    if REMOTE:
        return _gio.call("meta:dset_layout", path, list(names))
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gio"))
    import meta
    return meta.dset_layout(path, list(names))


def header(path, dset="exchange/data", extra=("exchange/theta",)):
    if REMOTE:
        return _gio.call("meta:h5_header", path, dset, tuple(extra))
    with h5py.File(path, "r") as f:
        d = f[dset]
        out = dict(shape=tuple(d.shape), dtype=d.dtype.str, chunks=d.chunks)
        out["extra"] = {k: (f[k][:] if k in f else None) for k in extra}
    return out


def attrs(path, name=None):
    if REMOTE:
        return _gio.call("meta:file_attrs", path, name)
    with h5py.File(path, "r") as f:
        o = f[name] if name else f
        return dict(o.attrs)


class _Raw:
    """pread / pwrite on a path, locally or through gio."""

    def __init__(self, path, write=False):
        self.path = path
        if REMOTE:
            self.f = _gio.RemoteFile(path, write=write)
        else:
            self.fd = os.open(path, os.O_RDWR if write else os.O_RDONLY)

    def read_into(self, off, buf):
        if REMOTE:
            self.f.pread_into(off, buf)
            return
        mv = memoryview(buf).cast("B")
        got = 0
        while got < len(mv):
            n = os.preadv(self.fd, [mv[got:]], off + got)
            if n <= 0:
                raise IOError(f"{self.path}: short read at {off + got}")
            got += n

    def write(self, off, buf):
        if REMOTE:
            self.f.pwrite(off, np.ascontiguousarray(buf))
            return
        mv = memoryview(np.ascontiguousarray(buf)).cast("B")
        pos = 0
        while pos < len(mv):
            pos += os.pwrite(self.fd, mv[pos:], off + pos)

    def fsync(self):
        if REMOTE:
            self.f.fsync()
        else:
            os.fdatasync(self.fd)

    def close(self):
        if not REMOTE:
            os.close(self.fd)


class FrameRows:
    def __init__(self, path, dset="exchange/data", pool=None):
        L = _layout(path, [dset])[dset]
        if L is None:
            raise SystemExit(f"{path}: no {dset}")
        self.n, self.H, self.W = L["shape"]
        self.dtype = np.dtype(L["dtype"])
        self.row = self.W * self.dtype.itemsize
        fb = self.H * self.row
        if L["chunks"] is None:
            if L["offset"] is None:
                raise SystemExit(f"{path}:{dset} not allocated")
            self.off = [L["offset"] + i * fb for i in range(self.n)]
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

    def frame(self, i):
        return self.read(0, self.H, [i])[0]

    def close(self):
        self.raw.close()


class Contig:
    def __init__(self, path, name, layout=None):
        L = (layout or _layout(path, [name]))[name]
        if L is None or L["chunks"] is not None or L["offset"] is None:
            raise SystemExit(f"{path}:{name}: not a contiguous allocated dataset")
        self.shape, self.dtype, self.off0 = tuple(L["shape"]), np.dtype(L["dtype"]), L["offset"]
        self.strides = np.cumprod((self.shape[1:] + (1,))[::-1])[::-1] * self.dtype.itemsize
        self.raw = _Raw(path)

    def read(self):
        out = np.empty(self.shape, self.dtype)
        self.raw.read_into(self.off0, out)
        return out

    def block(self, i):
        out = np.empty(self.shape[1:], self.dtype)
        self.raw.read_into(self.off0 + i * self.strides[0], out)
        return out

    def rows(self, prefix, r0, r1):
        """d[prefix..., r0:r1, ...]; the slice must be the last non-trivial cut
        so the result is contiguous in the file."""
        ax = len(prefix)
        off = self.off0 + sum(int(p) * self.strides[k] for k, p in enumerate(prefix)) + r0 * self.strides[ax]
        out = np.empty((r1 - r0,) + self.shape[ax + 1:], self.dtype)
        self.raw.read_into(off, out)
        return out

    def close(self):
        self.raw.close()


class Writer(_Raw):
    def __init__(self, path):
        super().__init__(path, write=True)

    def pwrite(self, off, buf):
        self.write(off, buf)
