#!/usr/bin/env python
"""Fast copy within GPFS from several nodes at once.  Each node runs this with
its index K of N; node K copies blocks b with b % N == K of every file, using
T threads and O_DIRECT (except a short last block).  Destination files must
exist with the right size first (--init on one node).
  python pcopy.py --init DST_DIR SRC...          (once)
  python pcopy.py K N DST_DIR SRC...             (on every node)"""
import mmap
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

BS = 64 << 20
T = int(os.environ.get("PCOPY_THREADS", 32))

if sys.argv[1] == "--init":
    dst = sys.argv[2]
    for s in sys.argv[3:]:
        d = os.path.join(dst, os.path.basename(s))
        with open(d, "wb") as f:
            f.truncate(os.path.getsize(s))
    print("init", len(sys.argv) - 3, "files", flush=True)
    sys.exit(0)

K, N, dst = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
srcs = sys.argv[4:]
jobs = []
for s in srcs:
    n = os.path.getsize(s)
    d = os.path.join(dst, os.path.basename(s))
    for b in range(K, (n + BS - 1) // BS, N):
        jobs.append((s, d, b * BS, min(BS, n - b * BS)))
total = sum(j[3] for j in jobs)
fds, bufs = {}, {}


def fd(path, write, direct):
    key = (path, write, direct)
    if key not in fds:
        fds[key] = os.open(path, (os.O_WRONLY if write else os.O_RDONLY) | (os.O_DIRECT if direct else 0))
    return fds[key]


import threading
lock = threading.Lock()
local = threading.local()
done = [0]
t0 = time.time()


def one(job):
    s, d, off, n = job
    if not hasattr(local, "buf"):
        local.buf = mmap.mmap(-1, BS)
    mv = memoryview(local.buf)
    direct = n % 4096 == 0
    with lock:
        fi, fo = fd(s, False, direct), fd(d, True, direct)
    got = 0
    while got < n:
        got += os.preadv(fi, [mv[got:n]], off + got)
    put = 0
    while put < n:
        put += os.pwrite(fo, mv[put:n], off + put)
    with lock:
        done[0] += n
        if done[0] // (500 << 30) != (done[0] - n) // (500 << 30):
            dt = time.time() - t0
            print(f"node {K}: {done[0] / 1e12:.2f} of {total / 1e12:.2f} TB, "
                  f"{done[0] / dt / 1e9:.2f} GB/s", flush=True)


with ThreadPoolExecutor(T) as p:
    list(p.map(one, jobs))
for f in fds.values():
    os.fsync(f) if False else None
    os.close(f)
dt = time.time() - t0
print(f"node {K}: done {total / 1e12:.2f} TB in {dt / 60:.1f} min = {total / dt / 1e9:.2f} GB/s", flush=True)
