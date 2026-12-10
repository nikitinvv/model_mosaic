#!/usr/bin/env python
"""Many tiles (combine_tile.py) from one mpiexec, in groups of K ranks per ring.

    mpiexec ... python tiles_driver.py --ring NAME OUT LOG [--ring ...] [--ranks-per-ring K] \
        -- <combine_tile.py args>
"""
import contextlib
import os
import sys
import time
import traceback

from mpi4py import MPI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse(argv):
    if "--" not in argv:
        raise SystemExit("usage: tiles_driver.py --ring NAME OUT LOG ... -- <combine_tile args>")
    i = argv.index("--")
    own, common = argv[:i], argv[i + 1:]
    rings, k, j = [], 0, 0
    while j < len(own):
        if own[j] == "--ring":
            rings.append(tuple(own[j + 1:j + 4]))
            j += 4
        elif own[j] == "--ranks-per-ring":
            k = int(own[j + 1])
            j += 2
        else:
            raise SystemExit(f"tiles_driver.py: unknown option {own[j]}")
    return rings, k, common


def main():
    import combine_tile
    import gio_h5

    comm = MPI.COMM_WORLD
    rank, size = comm.rank, comm.size
    rings, k, common = parse(sys.argv[1:])
    if not rings:
        return
    k = min(k or max(1, size // len(rings)), size)
    G = size // k                            # groups; ranks >= G*k stay idle
    group = rank // k if rank < G * k else G
    sub = comm.Split(color=group, key=rank)
    if "--io-threads" not in common:
        common = common + ["--io-threads", str(max(16, 64 // k))]
    if rank == 0:
        print(f"{time.strftime('%H:%M:%S')} {len(rings)} rings on {size} ranks: {G} groups of {k} "
              f"rank(s), {min(G, len(rings))} rings at a time", flush=True)

    def logged(log, fn, *args):
        """fn(*args) with output to log; (True, value) or (False, None)"""
        with open(log, "a") as fh, contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            try:
                return True, fn(*args)
            except SystemExit as e:
                if e.code not in (None, 0):
                    print(f"[rank {rank}] exit: {e.code}", flush=True)
                return e.code in (None, 0), None
            except BaseException:
                print(f"[rank {rank}] EXCEPTION:", flush=True)
                traceback.print_exc()
                return False, None

    failed = []
    if group < G:
        lead = sub.rank == 0
        for name, out, log in rings[group::G]:
            if os.path.exists(out):
                continue
            a = combine_tile.parse(common + ["--name", name, "--out", out])
            plan, ok = None, False
            if lead:
                print(f"{time.strftime('%H:%M:%S')} {name}: start on {k} rank(s) "
                      f"({os.uname().nodename.split('.')[0]})", flush=True)
                open(log, "w").close()
                ok, plan = logged(log, combine_tile.setup, a)
                ok = ok and plan is not None and logged(log, combine_tile.init, a, plan)[0]
            plan, ok = sub.bcast((plan, ok), root=0)
            if ok:                           # layouts read once, by the first rank
                try:
                    gio_h5.preload(sub, combine_tile.layouts(a, plan) if lead else [])
                except SystemExit as e:
                    ok = False
                    if lead:
                        with open(log, "a") as fh:
                            print(f"preload failed: {e}", file=fh, flush=True)
            if ok:
                logged(log, combine_tile.work, a, plan, sub.rank, k, sub)
            sub.Barrier()
            if lead:
                if ok and logged(log, combine_tile.finish, a, plan)[0] and os.path.exists(out):
                    print(f"{time.strftime('%H:%M:%S')} {name}: done", flush=True)
                else:
                    failed.append(name)
                    print(f"FAILED: {name}, see {log}", flush=True)
    failed = sum(comm.allgather(failed), [])
    if rank == 0:
        print(f"{time.strftime('%H:%M:%S')} tiles: {len(rings) - len(failed)} of {len(rings)} done"
              + (f"; failed: {' '.join(failed)}" if failed else ""), flush=True)
    comm.Barrier()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
