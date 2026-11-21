#!/bin/bash
# full2 on /gdata: wait for the running rec.h5 copy, copy stitched.h5 to /gdata
# with gcopy, then Paganin + FBP through gio (run_gdata.sh).  Log: $L
MM=/home/beams2/VNIKITIN/mosaic_modeling/modeling
E=/home/beams2/VNIKITIN/miniforge3/envs/tomocupy-mpi/bin
G=$MM/gio
SRC=/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched/model_big1x/stitched.h5
DDIR=/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/big_sandstone_full2_104_121_stitched
L=/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched_gdata.log
log() { echo "=== $*  $(date)" >> $L; }

log "waiting for the rec.h5 copy"
until grep -a -q -E "wrote .* files|ERROR|Abort" $G/logs/gcopy_sandstone_full_rec.log; do sleep 60; done
grep -a -q "CRC errors: 0" $G/logs/gcopy_sandstone_full_rec.log || { log "rec.h5 copy not clean, stopping"; exit 1; }
log "rec.h5 copy done; copying stitched.h5 to $DDIR"
cd /tmp
$E/mpirun -H tomo4:3,tomdet:3,tomodata2:8 -n 14 -x PATH=$E:$PATH $G/ib_env.sh $E/python \
    $G/gcopy.py $SRC $DDIR --threads 12 > $G/logs/gcopy_full2_stitched.log 2>&1
grep -a -q "CRC errors: 0" $G/logs/gcopy_full2_stitched.log || { log "stitched copy failed, see $G/logs/gcopy_full2_stitched.log"; exit 1; }
log "stitched.h5 copied; steps 2-3 through gio"
cd $MM/../datasets/big_sandstone2
DDIR=$DDIR bash run_gdata.sh >> $L 2>&1 || { log "run_gdata FAILED"; exit 1; }
log "all done"
