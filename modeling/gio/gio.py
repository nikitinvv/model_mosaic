"""I/O forwarding over MPI: compute ranks read/write files on a file system
they cannot see (/gdata, GPFS) through I/O-server ranks on the nodes that
mount it (tomdet, tomo4), over InfiniBand.

Roles: GIO_SERVERS="tomdet:3,tomo4:3" -> on each named host the LAST k local
ranks are servers; everything else computes.  init() splits COMM_WORLD; the
compute ranks get gio.COMM (use it instead of COMM_WORLD), the servers run
serve() until every compute rank has said goodbye.

Client API (compute ranks, thread-safe; needs MPI_THREAD_MULTIPLE):
    call("module:function", *args)      run a function on server 0 (metadata:
                                         HDF5 headers, file creation, offsets)
    f = RemoteFile(path, write=False)
    f.pread_into(offset, buf)            fill a contiguous writable buffer
    f.pwrite(offset, buf)                write a contiguous buffer
    f.fsync()
Requests are cut at STRIPE boundaries and spread over the servers by offset,
so one large read uses every server (both GPFS links) in parallel.
"""
import importlib
import mmap
import os
import pickle
import queue
import socket
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from mpi4py import MPI

STRIPE = int(os.environ.get("GIO_STRIPE_MB", 16)) << 20     # max bytes per request (16 MB measured best)
ALIGN = 4096
T_REQ = 1
WORLD = MPI.COMM_WORLD
COMM = None           # compute ranks' communicator (set by init)
SERVERS = []          # world ranks of the servers
ROLE = None
_tag_lock = threading.Lock()
_tag = [0]
_TAG_UB = None


# ------------------------------------------------------------------ setup
def _role():
    spec = os.environ.get("GIO_SERVERS", "")
    host = socket.gethostname().split(".")[0]
    lr = int(os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK", 0))
    ls = int(os.environ.get("OMPI_COMM_WORLD_LOCAL_SIZE", 1))
    for item in filter(None, spec.split(",")):
        h, k = item.split(":")
        if host.startswith(h) and lr >= ls - int(k):
            return "server"
    return "compute"


def init():
    """Split the job into servers and compute ranks.  Returns the role."""
    global COMM, SERVERS, ROLE, _TAG_UB
    ROLE = _role()
    roles = WORLD.allgather(ROLE)
    SERVERS = [r for r, x in enumerate(roles) if x == "server"]
    COMM = WORLD.Split(0 if ROLE == "compute" else 1, WORLD.rank)
    ub = WORLD.Get_attr(MPI.TAG_UB)
    _TAG_UB = min(int(ub) if ub else 32767, 1 << 30)
    if not SERVERS:
        raise SystemExit("gio: no server ranks (GIO_SERVERS=%r)" % os.environ.get("GIO_SERVERS"))
    if WORLD.rank == 0 or (ROLE == "server" and WORLD.rank == SERVERS[0]):
        th = MPI.Query_thread()
        print(f"gio: {len(SERVERS)} servers {SERVERS}, {WORLD.size - len(SERVERS)} compute ranks, "
              f"thread level {th} (multiple={MPI.THREAD_MULTIPLE})", flush=True)
    return ROLE


def active():
    return ROLE == "compute" and bool(SERVERS)


def _next_tag():
    with _tag_lock:
        _tag[0] = (_tag[0] + 2) % (_TAG_UB - 100)
        return 100 + _tag[0]


# ------------------------------------------------------------------ server
class _Server:
    def __init__(self, nthreads):
        self.pool = ThreadPoolExecutor(nthreads)
        self.out = queue.Queue()             # finished jobs -> main thread sends
        self.fds = {}
        self.fd_lock = threading.Lock()
        self.bufs = queue.Queue()
        for _ in range(nthreads + 8):
            self.bufs.put(mmap.mmap(-1, STRIPE))
        self.pending = []                    # (request, buffer or None)

    def fd(self, path, write, direct):
        key = (path, write, direct)
        with self.fd_lock:
            if key not in self.fds:
                fl = (os.O_RDWR if write else os.O_RDONLY) | (os.O_DIRECT if direct else 0)
                self.fds[key] = os.open(path, fl)
            return self.fds[key]

    def close_path(self, path):
        with self.fd_lock:
            for k in [k for k in self.fds if k[0] == path]:
                os.close(self.fds.pop(k))

    # jobs run in the thread pool; results go to self.out
    def job_read(self, src, tag, path, off, n, buf):
        try:
            direct = off % ALIGN == 0
            want = n + (-n) % ALIGN if direct else n
            mv = memoryview(buf)
            fd = self.fd(path, False, direct)
            got = 0
            while got < n:
                r = os.preadv(fd, [mv[got:want]], off + got)
                if r <= 0:
                    raise IOError(f"short read {path} @ {off + got} ({got} of {n})")
                got += r
            self.out.put(("read", src, tag, buf, n, None))
        except Exception:
            self.out.put(("read", src, tag, buf, 0, traceback.format_exc()))

    def job_write(self, src, tag, path, off, n, buf):
        try:
            direct = off % ALIGN == 0 and n % ALIGN == 0
            fd = self.fd(path, True, direct)
            mv = memoryview(buf)[:n]
            done = 0
            while done < n:
                done += os.pwrite(fd, mv[done:], off + done)
            self.out.put(("ack", src, tag, buf, n, None))
        except Exception:
            self.out.put(("ack", src, tag, buf, 0, traceback.format_exc()))

    def job_call(self, src, tag, fn, args, kwargs):
        try:
            mod, name = fn.split(":")
            res = getattr(importlib.import_module(mod), name)(*args, **kwargs)
            self.out.put(("call", src, tag, None, res, None))
        except Exception:
            self.out.put(("call", src, tag, None, None, traceback.format_exc()))

    def job_fsync(self, src, tag, path):
        try:
            with self.fd_lock:
                fds = [v for k, v in self.fds.items() if k[0] == path and k[1]]
            for f in fds:
                os.fsync(f)
            self.out.put(("call", src, tag, None, True, None))
        except Exception:
            self.out.put(("call", src, tag, None, None, traceback.format_exc()))

    def run(self, nclients):
        bye = 0
        st = MPI.Status()
        idle = 0
        while bye < nclients or self.pending or not self.out.empty() or \
                self.pool._work_queue.qsize():
            busy = False
            # take a new request only when a buffer is free: the main thread
            # must never block, it is the one that frees buffers
            while not self.bufs.empty() and \
                    WORLD.Iprobe(source=MPI.ANY_SOURCE, tag=T_REQ, status=st):
                busy = True
                src = st.Get_source()
                req = WORLD.recv(source=src, tag=T_REQ)
                op = req[0]
                if op == "bye":
                    bye += 1
                elif op == "read":
                    _, tag, path, off, n = req
                    self.pool.submit(self.job_read, src, tag, path, off, n, self.bufs.get())
                elif op == "write":
                    _, tag, path, off, n = req
                    buf = self.bufs.get()
                    WORLD.Recv([np.frombuffer(buf, np.uint8, n), MPI.BYTE], source=src, tag=tag)
                    self.pool.submit(self.job_write, src, tag, path, off, n, buf)
                elif op == "call":
                    _, tag, fn, args, kwargs = req
                    self.pool.submit(self.job_call, src, tag, fn, args, kwargs)
                elif op == "fsync":
                    _, tag, path = req
                    self.pool.submit(self.job_fsync, src, tag, path)
                elif op == "close":
                    _, tag, path = req
                    self.close_path(path)
                    self.out.put(("call", src, tag, None, True, None))
            while True:
                try:
                    kind, src, tag, buf, val, err = self.out.get_nowait()
                except queue.Empty:
                    break
                busy = True
                if kind == "read":
                    r1 = WORLD.isend((val, err), dest=src, tag=tag)
                    reqs = [r1]
                    if err is None:
                        reqs.append(WORLD.Isend([np.frombuffer(buf, np.uint8, val), MPI.BYTE],
                                                dest=src, tag=tag + 1))
                    self.pending.append((reqs, buf))
                elif kind == "ack":
                    self.pending.append(([WORLD.isend((val, err), dest=src, tag=tag)], buf))
                else:
                    self.pending.append(([WORLD.isend((val, err), dest=src, tag=tag)], None))
            keep = []
            for reqs, buf in self.pending:
                if all(r.Test() for r in reqs):
                    if buf is not None:
                        self.bufs.put(buf)
                else:
                    keep.append((reqs, buf))
            self.pending = keep
            if busy:
                idle = 0
            else:
                idle += 1
                if idle > 100:
                    time.sleep(0.0002)
        self.pool.shutdown(wait=True)
        for f in self.fds.values():
            try:
                os.fsync(f)
            except OSError:
                pass
            os.close(f)


def serve(nthreads=None):
    nthreads = nthreads or int(os.environ.get("GIO_THREADS", 32))
    _Server(nthreads).run(WORLD.size - len(SERVERS))


# ------------------------------------------------------------------ client
class GioError(IOError):
    pass


class _Comm:
    """One thread per compute process does all gio MPI traffic: callers queue
    requests and wait on futures; this thread keeps many non-blocking
    transfers in flight (many threads in MPI at once serialise badly)."""

    def __init__(self):
        self.q = queue.Queue()
        self.pending = []
        self.th = threading.Thread(target=self.loop, daemon=True, name="gio-comm")
        self.th.start()

    def submit(self, item):
        from concurrent.futures import Future
        fut = Future()
        item["fut"] = fut
        self.q.put(item)
        return fut

    def start(self, it):
        s, tag = it["server"], it["tag"]
        k = it["kind"]
        if k == "read":
            it["dreq"] = WORLD.Irecv([it["buf"], MPI.BYTE], source=s, tag=tag + 1)
            it["hreq"] = WORLD.isend(("read", tag, it["path"], it["off"], len(it["buf"])),
                                     dest=s, tag=T_REQ)
        elif k == "write":
            it["hreq"] = WORLD.isend(("write", tag, it["path"], it["off"], len(it["buf"])),
                                     dest=s, tag=T_REQ)
            it["dreq"] = WORLD.Isend([it["buf"], MPI.BYTE], dest=s, tag=tag)
        else:                                   # call / fsync / close
            it["hreq"] = WORLD.isend(it["msg"], dest=s, tag=T_REQ)
            it["dreq"] = None
        it["status"] = None
        self.pending.append(it)

    def progress(self, it):
        """True when the item is finished (future set)."""
        s, tag = it["server"], it["tag"]
        if it["status"] is None:
            if not WORLD.Iprobe(source=s, tag=tag):
                return False
            it["status"] = WORLD.recv(source=s, tag=tag)
            it["hreq"].wait()
            val, err = it["status"]
            if err is not None:
                if it["kind"] == "read":           # no data will come
                    it["dreq"].Cancel()
                    it["dreq"].Wait()
                it["fut"].set_exception(GioError(f"gio {it['kind']} failed on the server:\n{err}"))
                return True
        if it["dreq"] is not None and not it["dreq"].Test():
            return False
        it["fut"].set_result(it["status"][0])
        return True

    def loop(self):
        while True:
            busy = False
            while True:
                try:
                    it = self.q.get_nowait() if self.pending else self.q.get(timeout=0.05)
                except queue.Empty:
                    break
                if it is None:
                    return
                self.start(it)
                busy = True
            if self.pending:
                left = []
                for it in self.pending:
                    try:
                        done = self.progress(it)
                    except Exception as e:          # never let the thread die
                        it["fut"].set_exception(e)
                        done = True
                    busy |= done
                    if not done:
                        left.append(it)
                self.pending = left
            if not busy and self.pending:
                time.sleep(0.00005)

    def stop(self):
        self.q.put(None)
        self.th.join()


_comm = None


def _c():
    global _comm
    if _comm is None:
        _comm = _Comm()
    return _comm


def shutdown():
    """Compute ranks: tell every server this rank is done."""
    if not active():
        return
    if _comm is not None:
        _comm.stop()
    for s in SERVERS:
        WORLD.send(("bye",), dest=s, tag=T_REQ)


def call(fn, *args, server=0, **kwargs):
    """Run "module:function"(*args, **kwargs) on a server, return the result."""
    tag = _next_tag()
    return _c().submit(dict(kind="call", server=SERVERS[server % len(SERVERS)], tag=tag,
                            msg=("call", tag, fn, args, kwargs))).result()


def _pieces(off, n):
    """cut [off, off+n) at STRIPE boundaries -> (offset, length, server)"""
    out, pos = [], off
    while pos < off + n:
        end = min(off + n, (pos // STRIPE + 1) * STRIPE)
        out.append((pos, end - pos, SERVERS[(pos // STRIPE) % len(SERVERS)]))
        pos = end
    return out


def _bytes(buf):
    mv = memoryview(buf)
    if not mv.contiguous:
        raise ValueError("gio needs a contiguous buffer")
    return mv.cast("B") if mv.format != "B" or mv.ndim != 1 else mv


class RemoteFile:
    def __init__(self, path, write=False):
        self.path, self.write = path, write

    def pread_async(self, off, buf):
        mv = _bytes(buf)
        return [_c().submit(dict(kind="read", server=s, tag=_next_tag(), path=self.path,
                                 off=o, buf=mv[o - off:o - off + n]))
                for o, n, s in _pieces(off, len(mv))]

    def pwrite_async(self, off, buf):
        mv = _bytes(buf)
        return [_c().submit(dict(kind="write", server=s, tag=_next_tag(), path=self.path,
                                 off=o, buf=mv[o - off:o - off + n]))
                for o, n, s in _pieces(off, len(mv))]

    def pread_into(self, off, buf):
        for f in self.pread_async(off, buf):
            f.result()
        return memoryview(buf).nbytes

    def pwrite(self, off, buf):
        for f in self.pwrite_async(off, buf):
            f.result()
        return memoryview(buf).nbytes

    def _all(self, op):
        futs = []
        for s in SERVERS:
            tag = _next_tag()
            futs.append(_c().submit(dict(kind=op, server=s, tag=tag, msg=(op, tag, self.path))))
        for f in futs:
            f.result()

    def fsync(self):
        self._all("fsync")

    def close(self):
        self._all("close")
