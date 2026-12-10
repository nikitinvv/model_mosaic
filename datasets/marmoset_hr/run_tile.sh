#!/bin/bash
# One marmoset_hr tile (all its segments) -> one corrected dataset on a uniform
# angle grid (combine_tile.py: flip, dezinger, dark/flat, combine, fw).
# Run on tomo4 (mounts /gdata, 4 GPUs):
#   bash run_tile.sh                         # marmoset_s2_L5_r1
#   NAME=marmoset_s2_L5_r2 bash run_tile.sh
#   ROWS="1168 1200" OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_r1.h5 bash run_tile.sh   # test slab
#   STEPS=plan bash run_tile.sh              # print segments / grid only

RAW_DIR=${RAW_DIR:-/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data}
NAME=${NAME:-marmoset_s2_L5_r1}
FLAT_END=${FLAT_END:-$RAW_DIR/marmoset_s2_L5_r4_0001.h5}   # closing flats (L5_r1: next flat set = L5_r4; "none" = start flats only)
OUT=${OUT:-/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/$NAME.h5}
ROWS=${ROWS:-}
DTHETA=${DTHETA:-}                # grid step; empty = rotation step of the longest segment (fine scans)
DARK_FROM=${DARK_FROM:-}          # file with darks if the tile has none
FLAT_FROM=${FLAT_FROM:-}
FLAT_POOL=${FLAT_POOL:-}          # files/globs whose flats form a time-sorted pool (overrides FLAT_END)
NGPUS=${NGPUS:-4}
GPU_OFFSET=${GPU_OFFSET:-0}       # first GPU (two tiles at once: NGPUS=2, GPU_OFFSET=0 / 2)
FW_SIGMA=${FW_SIGMA:-1}
FW_LEVEL=${FW_LEVEL:-7}
DEZINGER=${DEZINGER:-5}
DEZINGER_THR=${DEZINGER_THR:-5000}
EXTRA=${EXTRA:-}
STEPS=${STEPS:-run}            # plan | run

PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
export HDF5_USE_FILE_LOCKING=FALSE
HERE=$(cd "$(dirname "$0")" && pwd)
LOGDIR=$(dirname $OUT)/logs
mkdir -p $LOGDIR
LOG=$LOGDIR/$(basename $OUT .h5).log

A="--raw-dir $RAW_DIR --name $NAME --out $OUT --fw-sigma $FW_SIGMA --fw-level $FW_LEVEL \
   --dezinger $DEZINGER --dezinger-threshold $DEZINGER_THR $EXTRA"
[ "$FLAT_END" != none ] && A="$A --flat-end $FLAT_END"
[ -n "$ROWS" ] && A="$A --rows $ROWS"
[ -n "$DTHETA" ] && A="$A --dtheta $DTHETA"
[ -n "$DARK_FROM" ] && A="$A --dark-from $DARK_FROM"
[ -n "$FLAT_FROM" ] && A="$A --flat-from $FLAT_FROM"
[ -n "$FLAT_POOL" ] && A="$A --flat-pool $FLAT_POOL"

if [ "$STEPS" = plan ]; then
    $PY $HERE/combine_tile.py $A --plan
    exit
fi

check_log() {
    if grep -q -a -E "Traceback|INCOMPLETE" "$1"; then echo "FAILED, see $1"; exit 1; fi
}

echo "$NAME started $(date), log $LOG"
$PY $HERE/combine_tile.py $A --init > $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
for r in $(seq 0 $((NGPUS - 1))); do
    CUDA_VISIBLE_DEVICES=$((r + GPU_OFFSET)) OMP_NUM_THREADS=4 $PY $HERE/combine_tile.py $A --worker \
        --rank $r --size $NGPUS > $LOG.rank$r 2>&1 &
done
wait
for r in $(seq 0 $((NGPUS - 1))); do check_log $LOG.rank$r; done
$PY $HERE/combine_tile.py $A --finish >> $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
check_log $LOG
echo "$NAME done $(date): $OUT"
