"""run_main(main): on a crash on any rank, print a rank-tagged traceback and
MPI-Abort so the other ranks do not hang.  MPI.Finalize is skipped when
MOSAIC_SKIP_MPI_FINALIZE=1 (the launcher may then print a harmless warning)."""
import os
import sys
import traceback

import mpi4py

if os.environ.get("MOSAIC_SKIP_MPI_FINALIZE", "0") in ("1", "true", "True"):
    mpi4py.rc.finalize = False
from mpi4py import MPI  # noqa: E402

COMM = MPI.COMM_WORLD


def run_main(main_func) -> None:
    try:
        main_func()
    except SystemExit as e:
        if e.code in (None, 0):
            raise
        sys.stderr.write(f"[rank {COMM.rank}] {e.code}\n")
        sys.stderr.flush()
        COMM.Abort(1)
    except BaseException:
        sys.stderr.write(f"[rank {COMM.rank}] EXCEPTION, traceback follows:\n")
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        COMM.Abort(1)
