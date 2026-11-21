#!/bin/bash
# Shoffstall OsO4 mosaic (scans 056-060) with data and results on /gdata.
# Every rank's file I/O goes through gio servers on the two /gdata bridges
# (tomo4 + tomdet, 3 each) over InfiniBand; the GPU ranks run on all tomo machines.
# Init/finish of steps 0-1 run directly on tomo4 (it mounts /gdata).
#
#   step 0  fix2bm_prepass.py       shared eigenflats from the 100 flats of all scans,
#                                   per-projection weights + tilted stripe profiles
#   step 1  stitch_fold.py          dezinger, dynamic flat field + destripe, fw,
#                                   axis tilt/shift, vertical stitch, fold 360 -> 180
#   step 2  step7_paganin_large.py  Paganin
#   step 3  step8_fbp_fold.py       FBP
#
# Run on tomo4:   bash run_pipeline_gdata.sh
#   ROWS="4300 4620" DDIR=/gdata/.../test STEPS="1 2 3" bash run_pipeline_gdata.sh   (test slab)

# ---------------------------- settings ----------------------------
RAW_DIR=${RAW_DIR:-/gdata/dm/2BM/2026-10/2026-10-Nikitin-0/data/Shoffstall_OsO4_mosaic}
PREFIX=${PREFIX:-test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_}
SUFFIX=${SUFFIX:-_fixed}
SCANS=${SCANS:-"056 057 058 059 060"}   # top to bottom of the sample
STEP=${STEP:-4432}                       # rows between scans (3.1 mm / 0.6994 um, checked on a test slab)
AXIS_SLOPE=${AXIS_SLOPE:-0.0013}         # rotation axis tilt, column per row (find_axes.sh)
CENTER=${CENTER:-449}
TILE_AXES=${TILE_AXES:-"437.2 443.0 448.7 454.5 460.3"}
NEIGEN=${NEIGEN:-4}                      # shared eigenflats kept: 100 flats have 4 modes above noise
                                         # (relative eigenvalues 1, 0.35, 0.030, 0.0019; noise 0.0003)
FW_SIGMA=${FW_SIGMA:-1}
FW_LEVEL=${FW_LEVEL:-8}
DEZINGER=${DEZINGER:-5}
DEZINGER_THR=${DEZINGER_THR:-5000}
ENERGY=${ENERGY:-30}
PIXEL=${PIXEL:-0.6994e-6}
DISTANCE=${DISTANCE:-0.3}
ALPHA=${ALPHA:-1e-3}
FILTER=${FILTER:-shepp}
NZSLAB=${NZSLAB:-2}
BLOCK_ROWS=${BLOCK_ROWS:-128}
DDIR=${DDIR:-/gdata/dm/2BM/2026-10/2026-10-Nikitin-0/analysis/Shoffstall_OsO4_mosaic}
FIX2BM_DIR=${FIX2BM_DIR:-$DDIR/fix2bm}    # step 0 output (a test slab can reuse the full run's)
RUN=${RUN:-/home/beams2/VNIKITIN/mosaic_runs/shoffstall_OsO4$(basename $DDIR | sed 's/Shoffstall_OsO4_mosaic//')}  # logs + markers (seen by all ranks)
ROWS=${ROWS:-}
STEPS=${STEPS:-"0 1 2 3"}
# tomo4 first (prterun); tomo4: 4 GPU ranks + 3 gio servers, tomdet: 3 servers
HOSTS=${HOSTS:-tomo4:7,tomdet:3,tomo5:4,tomo2:3}   # tomo1: UCX cannot create DC endpoints (mlx5_0); adding tomo3 makes prterun segfault in libhwloc (2026-11-12)
NP=${NP:-17}
export GIO_SERVERS=${GIO_SERVERS:-tomdet:3,tomo4:3}
# ------------------------------------------------------------------

MM=/home/beams2/VNIKITIN/mosaic_modeling/modeling
# all steps in tomocupy-mpi: holotomocupy's prterun segfaults when tomo2 and tomo3
# are both in -H (2026-11-12); tomocupy-mpi's launches every host
PY_ENV=/home/beams2/VNIKITIN/miniforge3/envs/tomocupy-mpi/bin
TC_ENV=/home/beams2/VNIKITIN/miniforge3/envs/tomocupy-mpi/bin
export HDF5_USE_FILE_LOCKING=FALSE MOSAIC_SKIP_MPI_FINALIZE=1 MOSAIC_SINGLE_H5=1
cd $MM
mkdir -p $RUN
ROWS_OPTION=""; [ -n "$ROWS" ] && ROWS_OPTION="--rows $ROWS"
SCANS_INT=$(for s in $SCANS; do echo -n "$((10#$s)) "; done)
DXS=$(python3 -c "print(' '.join(f'{$CENTER - float(c):.2f}' for c in '$TILE_AXES'.split()))")

check_log() {
    if grep -q -a -E "Traceback|EXCEPTION|INCOMPLETE|non-zero status|gio .* failed" "$1"; then
        echo "FAILED, see $1"; exit 1
    fi
}
gio_run() {   # gio_run ENV_BIN step.py args...
    local E=$1; shift
    $E/mpirun -H $HOSTS -n $NP -x PATH=$E:$PATH -x HDF5_USE_FILE_LOCKING \
        -x MOSAIC_SKIP_MPI_FINALIZE -x MOSAIC_SINGLE_H5 -x GIO_SERVERS \
        $MM/gio/ib_env.sh $MM/gio/affinity.sh $E/python $MM/gio/run.py "$@"
}

if [[ $STEPS == *0* ]]; then
    echo "step 0 (2-BM flat pre-pass, gio) started  $(date)"
    LOG=$RUN/step0.log
    A0="--raw-dir $RAW_DIR --prefix $PREFIX --suffix $SUFFIX --scans $SCANS_INT --path $DDIR \
        --out-dir $FIX2BM_DIR --marker-dir $RUN/m0 --neigen $NEIGEN --nblocks 16 --sigma 60 \
        --shared-flats 20"
    $PY_ENV/python fix2bm_prepass.py $A0 --init > $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
    gio_run $PY_ENV $MM/fix2bm_prepass.py $A0 --worker >> $LOG 2>&1
    $PY_ENV/python fix2bm_prepass.py $A0 --finish >> $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
    check_log $LOG
    echo "step 0 done  $(date)"
fi
if [[ $STEPS == *1* ]]; then
    echo "step 1 (stitch + fold, gio) started  $(date)"
    LOG=$RUN/step1.log
    A1="--raw-dir $RAW_DIR --prefix $PREFIX --suffix $SUFFIX --center $CENTER --path $DDIR \
        --data-dir $DDIR --marker-dir $RUN/m1 $ROWS_OPTION \
        --scans $SCANS_INT --step $STEP --flats both --fix2bm $FIX2BM_DIR \
        --axis-slope $AXIS_SLOPE --tile-dx $DXS \
        --dezinger $DEZINGER --dezinger-threshold $DEZINGER_THR --fw-sigma $FW_SIGMA --fw-level $FW_LEVEL"
    $PY_ENV/python stitch_fold.py $A1 --init > $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
    gio_run $PY_ENV $MM/stitch_fold.py $A1 --worker >> $LOG 2>&1
    $PY_ENV/python stitch_fold.py $A1 --finish >> $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
    check_log $LOG
    echo "step 1 done  $(date)"
fi
if [[ $STEPS == *2* ]]; then
    echo "step 2 (Paganin, gio) started  $(date)"
    LOG=$RUN/step2.log
    SIZE=$($PY_ENV/python -c "import h5py; s=h5py.File('$DDIR/stitched.h5','r')['exchange/data'].shape; print(s[1], s[2])")
    NZ=${SIZE% *}; N=${SIZE#* }
    [ -n "$NZ" ] || { echo "cannot read $DDIR/stitched.h5"; exit 1; }
    gio_run $PY_ENV $MM/step7_paganin_large.py --ups 1 --path $DDIR --data-dir $DDIR \
        --nz $NZ --n $N --energy $ENERGY --voxelsize $PIXEL --distance $DISTANCE \
        --alpha $ALPHA --pad edge --chunk-nz 1024 --chunk-n 1024 > $LOG 2>&1
    check_log $LOG
    echo "step 2 done  $(date)"
fi
if [[ $STEPS == *3* ]]; then
    echo "step 3 (FBP, gio) started  $(date)"
    LOG=$RUN/step3.log
    gio_run $TC_ENV $MM/step8_fbp_fold.py --path $DDIR --data-dir $DDIR --filter $FILTER \
        --nzslab $NZSLAB --block-rows $BLOCK_ROWS > $LOG 2>&1
    check_log $LOG
    echo "step 3 done  $(date)"
fi
echo "finished: $DDIR/rec.h5  $(date)"
