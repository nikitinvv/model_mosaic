#!/bin/bash
# split rec12_bin2x2.h5 (2270 slices/part -> 9) and rec12.h5 (568 slices/part -> 72) into ~1 TB parts
T=/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank
P=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
S=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/splitvol.py
L=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/logs
export HDF5_USE_FILE_LOCKING=FALSE
log() { echo "=== $*  $(date)" >> $L/split_tomobank.log; }
for spec in "rec12_bin2x2.h5 2270" "rec12.h5 568"; do
    set -- $spec; F=$T/$1; N=$2; tag=${1%.h5}
    log "init $1 ($N slices/part)"
    $P -I $S init $F $N >> $L/split_tomobank.log 2>&1 || { log "init $1 FAILED"; exit 1; }
    ssh tomdet "HDF5_USE_FILE_LOCKING=FALSE $P -I $S run $F $N 0 2 12" > $L/split_${tag}_0.log 2>&1 &
    $P -I $S run $F $N 1 2 24 > $L/split_${tag}_1.log 2>&1
    wait
    grep -q "split done" $L/split_${tag}_0.log && grep -q "split done" $L/split_${tag}_1.log || { log "$1 FAILED"; exit 1; }
    chmod a+rw $T/${tag}_part*.h5
    log "$1 done"
done
log "all done"
