#!/usr/bin/env python
"""Run a pipeline step with I/O forwarding:
    mpirun ... gio/ib_env.sh python gio/run.py STEP.py ARGS...
Ranks named by GIO_SERVERS become I/O servers (they never import the step);
the others run STEP.py with mpi_utils.COMM/RANK/SIZE set to the compute-only
communicator.  A crash on a compute rank aborts the whole job."""
import os
import runpy
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]

import gio  # noqa: E402

role = gio.init()
if role == "server":
    try:
        gio.serve()
    except Exception:
        traceback.print_exc()
        gio.WORLD.Abort(1)
    sys.exit(0)

# compute rank: make every "from mpi_utils import COMM, RANK, SIZE" see the
# compute communicator, then run the step as __main__
import mpi_utils  # noqa: E402
mpi_utils.COMM = gio.COMM
mpi_utils.RANK = gio.COMM.Get_rank()
mpi_utils.SIZE = gio.COMM.Get_size()
script, sys.argv = sys.argv[1], sys.argv[1:]
code = 0
try:
    runpy.run_path(script, run_name="__main__")
except SystemExit as e:
    code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    if not isinstance(e.code, int) and e.code is not None:
        print(f"SystemExit: {e.code}", flush=True)     # the message, else lost
except Exception:
    traceback.print_exc()
    sys.stdout.flush()
    gio.WORLD.Abort(1)
gio.COMM.Barrier()
gio.shutdown()
sys.exit(code)
