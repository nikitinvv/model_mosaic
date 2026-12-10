#!/usr/bin/env python
"""Copy files from /data2 to /gdata over MPI: reader ranks on the machine that
holds the data disk (tomodata2) read with O_DIRECT and send blocks over
InfiniBand to writer ranks on the GPFS bridges (tomdet, tomo4), which write
them with O_DIRECT.  Sparse files stay sparse (holes are skipped), and every
block is CRC-checked on arrival.

Roles come from the host name: ranks on READ_HOST read, the others write.
Launch (tomo4 must come first in -H, see gio/README):
  mpirun -H tomo4:2,tomdet:2,tomodata2:4 -n 8 gio/ib_env.sh python gio/gcopy.py SRC... DST_DIR

SRC may be files or directories (copied recursively); DST_DIR gets the
basenames of the SRC arguments.  Existing files of the same size are skipped
unless --force.
"""
import argparse
import traceback
import mmap
import os
import queue
import socket
import stat
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from mpi4py import MPI

READ_HOST = os.environ.get("GCOPY_READ_HOST", "tomodata2")
ALIGN = 4096
BIG = 1 << 30                 # files this large keep their descriptors open
T_HDR, T_DATA = 1, 2

c = MPI.COMM_WORLD
rank, size = c.rank, c.size
host = socket.gethostname().split(".")[0]
is_reader = host.startswith(READ_HOST)
roles = c.allgather(is_reader)
readers = [r for r in range(size) if roles[r]]
writers = [r for r in range(size) if not roles[r]]
gc = c.Split(int(is_reader), rank)          # readers / writers among themselves


def guarded(f):
    """thread-pool jobs: print any error and abort the whole job (no silent hangs)"""
    def g(*a):
        try:
            return f(*a)
        except Exception:
            print(f"[rank {rank} {host}] ERROR in {f.__name__}{a[:1] if a and not isinstance(a[0], bytes) else ''}:\n"
                  + traceback.format_exc(), flush=True)
            c.Abort(1)
    return g


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def marker(dpath):
    """done marker of a copied file: <dir>/.gcopy/<name>"""
    return os.path.join(os.path.dirname(dpath), ".gcopy", os.path.basename(dpath))


def walk(srcs, dst):
    """(src_path, dst_path, size, mode, mtime) for every regular file"""
    out, dirs = [], []
    for s in srcs:
        s = os.path.abspath(s)
        base = os.path.join(dst, os.path.basename(s.rstrip("/")))
        if os.path.isdir(s):
            for root, ds, fs in os.walk(s):
                rel = os.path.relpath(root, s)
                dirs.append(os.path.normpath(os.path.join(base, rel)))
                for f in sorted(fs):
                    p = os.path.join(root, f)
                    st = os.lstat(p)
                    if stat.S_ISREG(st.st_mode):
                        out.append((p, os.path.normpath(os.path.join(base, rel, f)),
                                    st.st_size, st.st_mode & 0o777, st.st_mtime))
        else:
            st = os.stat(s)
            out.append((s, base, st.st_size, st.st_mode & 0o777, st.st_mtime))
    return out, dirs


def extents(path, n, block):
    """data ranges (holes skipped), cut into blocks: [(offset, length)]"""
    fd = os.open(path, os.O_RDONLY)
    res, pos = [], 0
    try:
        while pos < n:
            try:
                d = os.lseek(fd, pos, os.SEEK_DATA)
            except OSError:          # no more data
                break
            h = min(os.lseek(fd, d, os.SEEK_HOLE), n)
            d0 = d - d % ALIGN                   # extents are fs-block aligned anyway
            for o in range(d0, h, block):
                res.append((o, min(block, h - o)))
            pos = h
    finally:
        os.close(fd)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", nargs="+")
    p.add_argument("dst")
    p.add_argument("--block-mb", type=int, default=64)
    p.add_argument("--threads", type=int, default=16, help="I/O threads per rank")
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-crc", action="store_true")
    a = p.parse_args()
    block = a.block_mb << 20
    if not readers or not writers:
        raise SystemExit(f"need ranks on {READ_HOST} and elsewhere: roles {roles}")

    # ---- plan (reader 0), create files (writer 0), skip done ones ----
    files = dirs = None
    if rank == readers[0]:
        files, dirs = walk(a.src, a.dst)
        log(f"{len(files)} files, {sum(f[2] for f in files) / 1e12:.3f} TB nominal; "
            f"readers {len(readers)} on {READ_HOST}, writers {len(writers)}")
    files, dirs = c.bcast((files, dirs), root=readers[0])
    skip = None
    if rank == writers[0]:
        skip = []
        for d in dirs + [os.path.dirname(f[1]) for f in files]:
            os.makedirs(d, exist_ok=True)
        for i, (_, dpath, n, mode, _) in enumerate(files):
            if not a.force and os.path.exists(dpath) and os.path.getsize(dpath) == n \
                    and os.path.exists(marker(dpath)):
                skip.append(i)
                continue
            with open(dpath, "wb") as f:
                f.truncate(n)                    # sparse; data blocks fill it
            os.chmod(dpath, mode | 0o200)
    skip = set(c.bcast(skip, root=writers[0]))
    todo = [i for i in range(len(files)) if i not in skip]
    if rank == readers[0] and skip:
        log(f"skipping {len(skip)} files already copied")

    # block list, split round-robin over readers; reader k sends to writers round-robin
    jobs = None
    if rank == readers[0]:
        jobs = [(i, o, n) for i in todo for o, n in extents(files[i][0], files[i][2], block)]
        log(f"{len(jobs)} blocks, {sum(j[2] for j in jobs) / 1e12:.3f} TB of data")
    jobs = c.bcast(jobs, root=readers[0])
    c.Barrier()
    t0 = time.time()

    if is_reader:
        k = readers.index(rank)
        mine = jobs[k::len(readers)]
        nw = len(writers)
        q = queue.Queue(maxsize=2 * a.threads)
        free = queue.Queue()
        for _ in range(2 * a.threads + 2):
            free.put(mmap.mmap(-1, block))
        fds = {}
        lock = threading.Lock()

        def fd_of(i):
            with lock:
                if i not in fds:
                    fds[i] = os.open(files[i][0], os.O_RDONLY | os.O_DIRECT)
                return fds[i]

        @guarded
        def read(job):
            i, o, n = job
            buf = free.get()
            mv = memoryview(buf)
            want = n + (-n) % ALIGN                # O_DIRECT: whole sectors
            big = files[i][2] >= BIG                # keep big files open, small: per block
            fd = fd_of(i) if big else os.open(files[i][0], os.O_RDONLY | os.O_DIRECT)
            got = 0
            try:
                while got < n:
                    r = os.preadv(fd, [mv[got:want]], o + got)
                    if r <= 0:
                        raise IOError(f"short read {files[i][0]} @ {o + got}")
                    got += r
            finally:
                if not big:
                    os.close(fd)
            crc = 0 if a.no_crc else zlib.crc32(mv[:n])
            q.put((i, o, n, crc, buf))

        @guarded
        def producer():
            with ThreadPoolExecutor(a.threads) as pool:
                list(pool.map(read, mine))
            q.put(None)

        threading.Thread(target=producer, daemon=True).start()
        sent, j, pend, tlast = 0, 0, [], time.time()
        while True:
            item = q.get()
            if item is None:
                break
            i, o, n, crc, buf = item
            w = writers[(k + j) % nw]
            j += 1
            c.send((i, o, n, crc), dest=w, tag=T_HDR)
            req = c.Isend([np.frombuffer(buf, np.uint8, n), MPI.BYTE], dest=w, tag=T_DATA)
            pend.append((req, buf))
            while len(pend) > 4 or (pend and pend[0][0].Test()):
                r, b = pend.pop(0)
                r.Wait()
                free.put(b)
            sent += n
            if time.time() - tlast > 30:
                tlast = time.time()
                log(f"reader {k}: {sent / 1e12:.3f} TB, {sent / (tlast - t0) / 1e9:.2f} GB/s "
                    f"(x{len(readers)} readers ~ {len(readers) * sent / (tlast - t0) / 1e9:.1f} GB/s total)")
        for r, b in pend:
            r.Wait()
        for w in writers:
            c.send(None, dest=w, tag=T_HDR)
        for f in fds.values():
            os.close(f)
        total = gc.reduce(sent, root=0)
        if rank == readers[0]:
            dt = time.time() - t0
            log(f"sent {total / 1e12:.3f} TB in {dt:.0f}s = {total / dt / 1e9:.2f} GB/s")
    else:
        nr = len(readers)
        free = queue.Queue()
        for _ in range(a.threads + 4):
            free.put(mmap.mmap(-1, block))
        fds, lock, bad = {}, threading.Lock(), []

        def fds_of(i):
            with lock:
                if i not in fds:
                    d = files[i][1]
                    fds[i] = (os.open(d, os.O_WRONLY | os.O_DIRECT), os.open(d, os.O_WRONLY))
                return fds[i]

        @guarded
        def write(i, o, n, crc, buf):
            mv = memoryview(buf)[:n]
            if not a.no_crc and zlib.crc32(mv) != crc:
                bad.append((files[i][1], o))
            big = files[i][2] >= BIG
            direct = n % ALIGN == 0                 # last partial block: buffered
            if big:
                fd_d, fd_b = fds_of(i)
                fd = fd_d if direct else fd_b
            else:
                fd = os.open(files[i][1], os.O_WRONLY | (os.O_DIRECT if direct else 0))
            done = 0
            try:
                while done < n:
                    done += os.pwrite(fd, mv[done:], o + done)
                if not big and not direct:
                    os.fsync(fd)
            finally:
                if not big:
                    os.close(fd)
            free.put(buf)

        pool = ThreadPoolExecutor(a.threads)
        got, ndone, st = 0, 0, MPI.Status()
        while ndone < nr:
            hdr = c.recv(source=MPI.ANY_SOURCE, tag=T_HDR, status=st)
            if hdr is None:
                ndone += 1
                continue
            i, o, n, crc = hdr
            buf = free.get()
            c.Recv([np.frombuffer(buf, np.uint8, n), MPI.BYTE], source=st.Get_source(), tag=T_DATA)
            pool.submit(write, i, o, n, crc, buf)
            got += n
        pool.shutdown(wait=True)
        for fd_d, fd_b in fds.values():
            os.fsync(fd_b)
            os.close(fd_d)
            os.close(fd_b)
        bad = gc.gather(bad, root=0)
        if rank == writers[0]:
            bad = sum(bad, [])
            for i in todo:                         # sizes, mtimes, done markers
                src, dpath, n, mode, mtime = files[i]
                ok = os.path.getsize(dpath) == n and not any(b[0] == dpath for b in bad)
                os.utime(dpath, (mtime, mtime))
                os.chmod(dpath, mode)
                if ok:
                    os.makedirs(os.path.dirname(marker(dpath)), exist_ok=True)
                    open(marker(dpath), "w").close()
            log(f"wrote {len(todo)} files; CRC errors: {len(bad)}"
                + (f" first {bad[:3]}" if bad else ""))
    c.Barrier()


if __name__ == "__main__":
    main()
