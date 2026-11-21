"""gio request rate: compute rank 0 reads NREQ pieces of SIZE MB from FILE
with T threads (under gio/run.py)."""
import sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
import gio
from mpi_utils import COMM, RANK
fn = sys.argv[1]; nreq = int(sys.argv[2]); size = int(float(sys.argv[3]) * 2**20); T = int(sys.argv[4])
if RANK == 0:
    f = gio.RemoteFile(fn)
    offs = [i * 83408 * 37 for i in range(nreq)]
    bufs = [np.empty(size, np.uint8) for _ in range(T)]
    def one(i):
        f.pread_into(offs[i], bufs[i % T])
    t = time.time(); list(ThreadPoolExecutor(T).map(one, range(nreq))); dt = time.time() - t
    print(f"{nreq} x {size/2**20:.1f} MiB, {T} threads: {dt:.2f}s = {nreq/dt:.0f} req/s, {nreq*size/dt/1e9:.2f} GB/s", flush=True)
COMM.Barrier()
