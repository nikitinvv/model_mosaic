"""MPI bandwidth between I/O ranks (first NS ranks) and compute ranks (the rest):
each server streams REPS messages of MB MB to its clients (round-robin), then
receives the same back; aggregate GB/s for both directions.
  mpirun ... python mpi_bench.py NS [MB REPS]"""
import sys, time, socket
import numpy as np
from mpi4py import MPI
c = MPI.COMM_WORLD; r, n = c.rank, c.size
ns = int(sys.argv[1]); mb = int(sys.argv[2]) if len(sys.argv) > 2 else 256
reps = int(sys.argv[3]) if len(sys.argv) > 3 else 16
buf = np.ones(mb << 18, np.float32)                     # mb MB
clients = list(range(ns, n))
mine = [cl for i, cl in enumerate(clients) if i % ns == r] if r < ns else []
srv = (r - ns) % ns
host = socket.gethostname().split(".")[0]
print(f"rank {r} {host} {'server of '+str(mine) if r < ns else 'client of '+str(srv)}", flush=True)
for direction in ("server->client", "client->server"):
    c.Barrier(); t = time.time()
    reqs = []
    if r < ns:
        for k in range(reps):
            for cl in mine:
                reqs.append((c.Isend if direction[0] == "s" else c.Irecv)(buf, dest=cl) if direction[0] == "s"
                            else c.Irecv(np.empty_like(buf), source=cl))
    else:
        for k in range(reps):
            reqs.append(c.Irecv(np.empty_like(buf), source=srv) if direction[0] == "s"
                        else c.Isend(buf, dest=srv))
    MPI.Request.Waitall(reqs); c.Barrier(); dt = time.time() - t
    if r == 0:
        tot = len(clients) * reps * buf.nbytes
        print(f"{direction}: {tot / 1e9:.0f} GB in {dt:.2f}s = {tot / dt / 1e9:.2f} GB/s aggregate", flush=True)
