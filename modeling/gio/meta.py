"""Metadata operations run ON the I/O servers (gio.call("meta:fn", ...)):
the compute nodes cannot see the files, so HDF5 headers, file creation and
chunk offsets are handled here and only plain Python/numpy values go back."""
import os

import h5py
import numpy as np


def _plain(v):
    if isinstance(v, np.ndarray):
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return v


def exists(path):
    return os.path.exists(path)


def makedirs(path):
    os.makedirs(path, exist_ok=True)
    return True


def remove(path):
    if os.path.exists(path):
        os.remove(path)
    return True


def h5_header(path, dset="exchange/data", extra=("exchange/theta",)):
    """shape, dtype, chunks, compression, virtual flag, attrs of `dset`, plus
    the contents of small `extra` datasets (None when absent)."""
    with h5py.File(path, "r") as f:
        d = f[dset]
        out = dict(shape=tuple(d.shape), dtype=d.dtype.str, chunks=d.chunks,
                   compression=d.compression, is_virtual=d.is_virtual,
                   attrs={k: _plain(v) for k, v in d.attrs.items()})
        out["extra"] = {k: (f[k][:] if k in f else None) for k in extra}
    return out


def chunk_offsets(path, dset="exchange/data"):
    """{chunk start coords: byte offset} for every allocated, unfiltered chunk."""
    off = {}
    with h5py.File(path, "r") as f:
        dsid = f[dset].id

        def cb(info):
            if info.filter_mask == 0 and info.byte_offset is not None:
                off[tuple(int(c) for c in info.chunk_offset)] = int(info.byte_offset)

        dsid.chunk_iter(cb)
    return off


def create_h5(path, shape, dtype, chunks, attrs=None, datasets=None,
              dset="exchange/data"):
    """New file (replacing any old one): `dset` chunked, every chunk allocated
    at creation and never filled (file holes until written), 4 KiB aligned;
    `datasets` {name: array} written as given.  Returns chunk_offsets()."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    with h5py.File(path, "w", alignment_threshold=1, alignment_interval=4096,
                   libver="latest") as f:
        grp, name = os.path.split(dset)
        g = f.require_group(grp) if grp else f
        dcpl = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        if chunks is None:                 # contiguous (e.g. slices >= 4 GiB, HDF5's chunk limit)
            dcpl.set_layout(h5py.h5d.CONTIGUOUS)
        else:
            dcpl.set_chunk(tuple(int(c) for c in chunks))
        dcpl.set_alloc_time(h5py.h5d.ALLOC_TIME_EARLY)
        dcpl.set_fill_time(h5py.h5d.FILL_TIME_NEVER)
        dsid = h5py.h5d.create(g.id, name.encode(), h5py.h5t.py_create(np.dtype(dtype)),
                               h5py.h5s.create_simple(tuple(int(s) for s in shape)), dcpl=dcpl)
        d = h5py.Dataset(dsid)
        for k, v in (attrs or {}).items():
            d.attrs[k] = v
        for k, v in (datasets or {}).items():
            f.create_dataset(k, data=v)
        if chunks is None:                 # offsets of each leading-index block
            base = int(dsid.get_offset())
            blk = int(np.prod(shape[1:])) * np.dtype(dtype).itemsize
            return {(z,) + (0,) * (len(shape) - 1): base + z * blk for z in range(int(shape[0]))}
    return chunk_offsets(path, dset)


def set_attrs(path, attrs, dset="exchange/data"):
    with h5py.File(path, "r+") as f:
        for k, v in attrs.items():
            f[dset].attrs[k] = v
    return True


def read_values(path, key, z, y, step):
    """d[z, y, ::step] for a few (z, y): cheap 'is this region written' probes."""
    with h5py.File(path, "r") as f:
        d = f[key]
        return [d[zz, yy, ::step] for zz, yy in zip(z, y)]


def dset_layout(path, names):
    """{name: dict(shape, dtype, chunks, offset)} for datasets of `path`;
    offset = byte offset of a contiguous dataset (None if chunked/unallocated),
    for chunked (1, ...) datasets 'chunk_offsets' = byte offset per first index."""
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
                    info["offset"] = None
            else:
                off = {}

                def cb(ci):
                    if ci.filter_mask == 0 and ci.byte_offset is not None:
                        off[int(ci.chunk_offset[0])] = int(ci.byte_offset)

                d.id.chunk_iter(cb)
                info["chunk_offsets"] = [off.get(i) for i in range(0, d.shape[0], d.chunks[0])]
            out[n] = info
    return out


def file_attrs(path, name=None):
    """attributes of the file (or of dataset `name`) as plain values"""
    with h5py.File(path, "r") as f:
        o = f[name] if name else f
        return {k: _plain(v) for k, v in o.attrs.items()}


def read_dataset(path, name, sel=None):
    """small dataset (or a slice tuple of it) as an array"""
    with h5py.File(path, "r") as f:
        return f[name][sel] if sel is not None else f[name][()]
