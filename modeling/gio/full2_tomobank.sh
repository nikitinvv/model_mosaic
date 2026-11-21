#!/bin/bash
# full2 raw scans 104-121 -> tomobank: copy (both nodes), check angles, bin 2x2 / 4x4, permissions
A=/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094
T=$A/analysis/tomobank/raw          # raw scans live in tomobank/raw/
P=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
G=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio
L=$G/logs
export HDF5_USE_FILE_LOCKING=FALSE
log() { echo "=== $*  $(date)" >> $L/full2_tomobank.log; }
SRC=$(for s in $(seq 104 121); do echo -n "$A/data/big_sandstone_full2_$s.h5 "; done)
log "copy configs + init"
for s in $(seq 104 121); do cp $A/data/big_sandstone_full2_$s.config $T/; done
$P -I $G/pcopy.py --init $T $SRC >> $L/full2_tomobank.log 2>&1 || { log "init FAILED"; exit 1; }
log "copy"
ssh tomdet "$P -I $G/pcopy.py 0 2 $T $SRC" > $L/pcopy_full2_0.log 2>&1 &
$P -I $G/pcopy.py 1 2 $T $SRC > $L/pcopy_full2_1.log 2>&1
wait
grep -q done $L/pcopy_full2_0.log && grep -q done $L/pcopy_full2_1.log || { log "copy FAILED"; exit 1; }
DST=$(for s in $(seq 104 121); do echo -n "$T/big_sandstone_full2_$s.h5 "; done)
for s in $(seq 104 121); do b=big_sandstone_full2_$s.h5; [ $(stat -c %s $A/data/$b) = $(stat -c %s $T/$b) ] || { log "size mismatch $b"; exit 1; }; done
log "angles"
cd $T && $P -I $G/set_theta.py 18001 0 359.9118 $DST >> $L/full2_tomobank.log 2>&1
log "bin init"
$P -I $G/binvol.py init-raw $DST >> $L/full2_tomobank.log 2>&1 || { log "bin init FAILED"; exit 1; }
log "bin run"
ssh tomdet "HDF5_USE_FILE_LOCKING=FALSE $P -I $G/binvol.py run-raw 0 2 12 $DST" > $L/bin_full2_0.log 2>&1 &
$P -I $G/binvol.py run-raw 1 2 24 $DST > $L/bin_full2_1.log 2>&1
wait
grep -q "raw done" $L/bin_full2_0.log && grep -q "raw done" $L/bin_full2_1.log || { log "bin FAILED"; exit 1; }
for b in 2 4; do mv $T/big_sandstone_full2_*_bin${b}x${b}.h5 $T/../raw_bin${b}x${b}/; done
chmod a+rw $T/big_sandstone_full2_* $T/../raw_bin2x2/big_sandstone_full2_* $T/../raw_bin4x4/big_sandstone_full2_*
log "all done: raw $(ls $T | grep -c 'full2_[0-9]*.h5$'), raw_bin2x2 $(ls $T/../raw_bin2x2 | grep -c full2), raw_bin4x4 $(ls $T/../raw_bin4x4 | grep -c full2)"
