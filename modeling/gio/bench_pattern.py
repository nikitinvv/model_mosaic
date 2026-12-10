"""FBP read pattern on paganin.h5: 5.3 MB pieces at row offsets (unaligned),
buffered vs O_DIRECT with the request widened to 4 KiB boundaries."""
import sys, os, time, mmap, h5py, numpy as np
from concurrent.futures import ThreadPoolExecutor
fn = sys.argv[1]; nreq = int(sys.argv[2]) if len(sys.argv) > 2 else 1500
with h5py.File(fn, "r") as f:
    d = f["exchange/data"]; nt, nz, n = d.shape; ct, cz, _ = d.chunks
    offs = {}
    d.id.chunk_iter(lambda i: offs.__setitem__(tuple(i.chunk_offset), i.byte_offset))
rows = min(64, nz)
jobs = [offs[(k - k % ct, 0, 0)] + ((k % ct) * cz) * n * 4 for k in range(0, nt, max(1, nt // nreq))][:nreq]
size = rows * n * 4
def run(direct, threads=32):
    fd = os.open(fn, os.O_RDONLY | (os.O_DIRECT if direct else 0))
    def one(o):
        buf = mmap.mmap(-1, size + 8192); mv = memoryview(buf)
        if direct:
            a = o - o % 4096; e = o + size; e += (-e) % 4096
            os.preadv(fd, [mv[:e - a]], a)
        else:
            os.preadv(fd, [mv[:size]], o)
    t = time.time(); list(ThreadPoolExecutor(threads).map(one, jobs)); dt = time.time() - t
    os.close(fd)
    print(f"{'O_DIRECT aligned' if direct else 'buffered unaligned'}: {len(jobs)} x {size/1e6:.1f} MB in {dt:.1f}s = {len(jobs)*size/dt/1e9:.2f} GB/s", flush=True)
run(True); run(False)
