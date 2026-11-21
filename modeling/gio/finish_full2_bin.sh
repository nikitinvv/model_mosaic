#!/bin/bash
# tomdet stopped: after tomo4's half, tomo4 does node 0's remaining blocks (skipping written ones), then move + chmod
R=/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank/raw
P=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
G=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio
L=$G/logs
export HDF5_USE_FILE_LOCKING=FALSE
log() { echo "=== $*  $(date)" >> $L/full2_tomobank.log; }
log "tomdet stopped; waiting for tomo4 half"
until grep -q "raw done" $L/bin_full2_1.log; do sleep 30; done
DST=$(for s in $(seq 104 121); do echo -n "$R/big_sandstone_full2_$s.h5 "; done)
log "tomo4: node 0 share (skip written blocks)"
BINVOL_SKIP_DONE=1 $P -I $G/binvol.py run-raw 0 2 24 $DST > $L/bin_full2_0b.log 2>&1
grep -q "raw done" $L/bin_full2_0b.log || { log "node 0 share FAILED"; exit 1; }
for b in 2 4; do mv $R/big_sandstone_full2_*_bin${b}x${b}.h5 $R/../raw_bin${b}x${b}/; done
chmod a+rw $R/big_sandstone_full2_* $R/../raw_bin2x2/big_sandstone_full2_* $R/../raw_bin4x4/big_sandstone_full2_*
log "all done: raw $(ls $R | grep -c 'full2_[0-9]*.h5$'), raw_bin2x2 $(ls $R/../raw_bin2x2 | grep -c full2), raw_bin4x4 $(ls $R/../raw_bin4x4 | grep -c full2)"
