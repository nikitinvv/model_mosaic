#!/bin/bash
# Full run of big_sandstone_full2 that fits /data2: steps 1-2, delete
# stitched.h5 (its row count / axis go to the FBP as --rows/--center), step 3.
# A failed step is retried twice (step 1 resumes from its markers, step 2 with --resume).
cd "$(dirname "$0")"
OUT=/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched
L=$OUT.log
P=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
run() {   # run <step> [extra env assignment for retries]
    for try in 1 2 3; do
        echo "=== step $1, try $try  $(date)" >> $L
        if [ $try -gt 1 ] && [ "$1" = 2 ]; then
            STEPS=$1 PAGANIN_EXTRA="--resume" bash run_pipeline_sandstone2.sh >> $L 2>&1 && return 0
        else
            STEPS=$1 bash run_pipeline_sandstone2.sh >> $L 2>&1 && return 0
        fi
        [ -f $OUT/step$1.log ] && cp $OUT/step$1.log $OUT/step$1_try$try.log
    done
    echo "=== step $1 FAILED 3 times, stopping  $(date)" >> $L; exit 1
}
run 1
run 2
read REAL AXIS < <($P -c "import h5py; a=h5py.File('$OUT/model_big1x/stitched.h5','r')['exchange/data'].attrs; print(int(a['real_rows']), float(a['axis_column']))")
[ -n "$REAL" ] && [ -s $OUT/model_big1x/paganin.h5 ] || { echo "=== no attrs/paganin, not deleting stitched.h5" >> $L; exit 1; }
echo "=== real_rows $REAL axis_column $AXIS; deleting stitched.h5  $(date)" >> $L
rm -f $OUT/model_big1x/stitched.h5
export FBP_EXTRA="--block-rows 128 --rows 0 $REAL --center $AXIS"
run 3
echo "=== all done  $(date)" >> $L
