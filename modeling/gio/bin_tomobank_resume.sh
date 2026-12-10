#!/bin/bash
# resume: node 0 raw (tomdet) was not started; wait for both raw halves, then rec12
T=/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank
P=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
B=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/binvol.py
L=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/logs
export HDF5_USE_FILE_LOCKING=FALSE
RAWS=$(ls $T/big_sandstone_full_[0-9][0-9][0-9].h5 | tr "\n" " ")
log() { echo "=== $*  $(date)" >> $L/bin_tomobank.log; }
log "resume: run raw node 0 on tomdet"
ssh tomdet "HDF5_USE_FILE_LOCKING=FALSE $P -I $B run-raw 0 2 12 $RAWS" > $L/bin_raw_0.log 2>&1
until grep -q "raw done" $L/bin_raw_1.log; do sleep 30; done
grep -q "raw done" $L/bin_raw_0.log || { log "raw node 0 FAILED"; exit 1; }
log "init rec"
$P -I $B init-rec $T/rec12.h5 >> $L/bin_tomobank.log 2>&1 || { log "init rec FAILED"; exit 1; }
log "run rec"
ssh tomdet "HDF5_USE_FILE_LOCKING=FALSE $P -I $B run-rec $T/rec12.h5 0 2 12" > $L/bin_rec_0.log 2>&1 &
$P -I $B run-rec $T/rec12.h5 1 2 24 > $L/bin_rec_1.log 2>&1
wait
grep -q "rec done" $L/bin_rec_0.log && grep -q "rec done" $L/bin_rec_1.log || { log "rec FAILED"; exit 1; }
chmod a+rw $T/*_bin*.h5
log "all done"
