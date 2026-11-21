"""gio self-test, run under gio/run.py: every compute rank writes its own
region of one file on /gdata (created on the server), reads it back and
compares; then a timed large read/write.  python gio/run.py gio/test_gio.py DIR [GB_PER_RANK]"""
import sys, time
import numpy as np
import gio
from mpi_utils import COMM, RANK, SIZE
d = sys.argv[1]; gb = float(sys.argv[2]) if len(sys.argv) > 2 else 1
path = f"{d}/gio_test.h5"
n = int(gb * 2**30) // 4                      # float32 per rank
n -= n % (1 << 20)
if RANK == 0:
    offs = gio.call("meta:create_h5", path, (SIZE, n), "f4", (1, n),
                    datasets={"exchange/theta": np.arange(5.0)})
    print("created", path, "chunk offsets", sorted(offs.items())[:2], flush=True)
else:
    offs = None
offs = COMM.bcast(offs)
f = gio.RemoteFile(path, write=True)
rng = np.random.default_rng(RANK)
a = rng.random(n, dtype=np.float32)
COMM.Barrier(); t = time.time()
f.pwrite(offs[(RANK, 0)], a)
COMM.Barrier(); tw = time.time() - t
if RANK == 0:
    f.fsync()
b = np.empty_like(a)
COMM.Barrier(); t = time.time()
f.pread_into(offs[(RANK, 0)], b)
COMM.Barrier(); tr = time.time() - t
ok = COMM.allreduce(int(np.array_equal(a, b)))
# odd sizes / unaligned offsets
c = np.empty(12345, np.uint8); f.pread_into(offs[(RANK, 0)] + 7, c)
ok2 = COMM.allreduce(int(np.array_equal(c, a.view(np.uint8)[7:7 + 12345])))
hdr = gio.call("meta:h5_header", path) if RANK == 0 else None
if RANK == 0:
    tot = SIZE * a.nbytes
    print(f"ranks {SIZE}: identical {ok}/{SIZE}, unaligned {ok2}/{SIZE}; "
          f"write {tot / tw / 1e9:.2f} GB/s, read {tot / tr / 1e9:.2f} GB/s ({tot / 1e9:.1f} GB); "
          f"header shape {hdr['shape']} theta {hdr['extra']['exchange/theta']}", flush=True)
    gio.call("meta:remove", path)
