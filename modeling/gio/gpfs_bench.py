"""GPFS throughput from one node: NT threads write then read one file of SIZE GB
with O_DIRECT in BS-MB blocks (thread k takes blocks k, k+NT, ...).
  python gpfs_bench.py PATH [SIZE_GB NT BS_MB] [--read-only|--write-only]"""
import mmap, os, sys, time
from concurrent.futures import ThreadPoolExecutor
path = sys.argv[1]
args = [a for a in sys.argv[2:] if not a.startswith("--")]
size = int(float(args[0]) * 2**30) if args else 64 * 2**30
nt = int(args[1]) if len(args) > 1 else 16
bs = (int(args[2]) if len(args) > 2 else 16) << 20
nb = size // bs
host = os.uname().nodename.split(".")[0]

def run(write):
    fd = os.open(path, (os.O_WRONLY | os.O_CREAT if write else os.O_RDONLY) | os.O_DIRECT, 0o644)
    def worker(k):
        buf = mmap.mmap(-1, bs); mv = memoryview(buf)
        if write: buf.write(os.urandom(1 << 20) * (bs >> 20))
        for b in range(k, nb, nt):
            n = (os.pwritev if write else os.preadv)(fd, [mv], b * bs)
            assert n == bs, n
    t = time.time()
    list(ThreadPoolExecutor(nt).map(worker, range(nt)))
    if write: os.fsync(fd)
    dt = time.time() - t; os.close(fd)
    print(f"{host} {'write' if write else 'read '} {nb * bs / 2**30:.0f} GiB in {dt:.1f}s = "
          f"{nb * bs / dt / 1e9:.2f} GB/s ({nt} threads, {bs >> 20} MB blocks)", flush=True)

if "--read-only" not in sys.argv: run(True)
if "--write-only" not in sys.argv: run(False)
