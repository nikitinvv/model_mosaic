#!/bin/bash
# One tile (combine_tile.py) with the GPU work on several tomo machines and
# every /gdata read/write going through gio I/O servers on tomo4 (the only
# GPU machine that mounts /gdata and can read this experiment) over InfiniBand.
# Init and finish run directly on tomo4.  Run on tomo4:
#   NAME=marmoset_s4_L5_r1 DARK_FROM=... FLAT_END=... bash run_tile_gio.sh
# Same settings as run_tile.sh, plus HOSTS / NP / GIO_SERVERS.

RAW_DIR=${RAW_DIR:-/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data}
NAME=${NAME:-marmoset_s4_L5_r1}
FLAT_END=${FLAT_END:-none}
OUT=${OUT:-/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/$NAME.h5}
ROWS=${ROWS:-}
DTHETA=${DTHETA:-}
DARK_FROM=${DARK_FROM:-}
FLAT_FROM=${FLAT_FROM:-}
FW_SIGMA=${FW_SIGMA:-1}
FW_LEVEL=${FW_LEVEL:-8}
DEZINGER=${DEZINGER:-5}
DEZINGER_THR=${DEZINGER_THR:-5000}
EXTRA=${EXTRA:-}
# tomo4 first (prterun); on tomo4 the last GIO_SERVERS ranks serve I/O, the
# rest compute.  tomo1 (UCX) and tomo3 (prterun + tomo2) left out, as before.
HOSTS=${HOSTS:-tomo4:8,tomo2:3,tomo5:4}
NP=${NP:-15}
export GIO_SERVERS=${GIO_SERVERS:-tomo4:4}
RUN=${RUN:-/home/beams2/VNIKITIN/mosaic_runs/marmoset_hr_$(basename $OUT .h5)}   # markers + logs (all ranks see it)

E=/home/beams2/VNIKITIN/miniforge3/envs/tomocupy-mpi/bin
MM=/home/beams2/VNIKITIN/mosaic_modeling/modeling
HERE=$MM/../datasets/marmoset_hr
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p $RUN
LOG=$RUN/tile.log

A="--raw-dir $RAW_DIR --name $NAME --out $OUT --marker-dir $RUN/markers \
   --fw-sigma $FW_SIGMA --fw-level $FW_LEVEL --dezinger $DEZINGER --dezinger-threshold $DEZINGER_THR $EXTRA"
[ "$FLAT_END" != none ] && A="$A --flat-end $FLAT_END"
[ -n "$ROWS" ] && A="$A --rows $ROWS"
[ -n "$DTHETA" ] && A="$A --dtheta $DTHETA"
[ -n "$DARK_FROM" ] && A="$A --dark-from $DARK_FROM"
[ -n "$FLAT_FROM" ] && A="$A --flat-from $FLAT_FROM"

check_log() {
    if grep -q -a -E "Traceback|INCOMPLETE|gio .* failed" "$1"; then echo "FAILED, see $1"; exit 1; fi
}

echo "$NAME (gio) started $(date), log $LOG"
$E/python $HERE/combine_tile.py $A --init > $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
$E/mpirun -H $HOSTS -n $NP -x PATH=$E:$PATH -x HDF5_USE_FILE_LOCKING -x GIO_SERVERS \
    $MM/gio/ib_env.sh $MM/gio/affinity.sh $E/python $MM/gio/run.py \
    $HERE/combine_tile.py $A --worker >> $LOG 2>&1
check_log $LOG
$E/python $HERE/combine_tile.py $A --finish >> $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
check_log $LOG
echo "$NAME done $(date): $OUT"
