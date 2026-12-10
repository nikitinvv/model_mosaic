#!/bin/bash
# big_sandstone_full2, steps 2-3 (Paganin, FBP) with the data on /gdata:
# every rank's file I/O goes through gio servers on tomdet + tomo4 (MPI over IB).
# Expects DDIR/stitched.h5.  Run on tomo2:  bash run_gdata.sh
# Test: DDIR=/gdata/.../test LOGDIR=/data2/.../test STEPS="2 3" bash run_gdata.sh

# ---------------------------- settings ----------------------------
DDIR=${DDIR:-/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/big_sandstone_full2_104_121_stitched}
LOGDIR=${LOGDIR:-/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched}
ENERGY=${ENERGY:-70}          # keV
PIXEL=${PIXEL:-1.889e-6}      # m
DISTANCE=${DISTANCE:-0.6}     # m
ALPHA=${ALPHA:-1e-4}          # Paganin alpha
FILTER=${FILTER:-ramp}        # FBP filter
NZSLAB=2
BLOCK_ROWS=128
STEPS=${STEPS:-"2 3"}
# tomo4 first (prterun bug); tomo4: 2 GPU ranks + 3 gio servers, tomdet: 3 servers
HOSTS=${HOSTS:-tomo4:5,tomdet:3,tomo5:4,tomo2:3,tomo3:2}
NP=${NP:-17}
export GIO_SERVERS=${GIO_SERVERS:-tomdet:3,tomo4:3}
# ------------------------------------------------------------------

MM=/home/beams2/VNIKITIN/mosaic_modeling/modeling
PY_ENV=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin
TC_ENV=/home/beams2/VNIKITIN/miniforge3/envs/tomocupy-mpi/bin
export HDF5_USE_FILE_LOCKING=FALSE MOSAIC_SKIP_MPI_FINALIZE=1 MOSAIC_SINGLE_H5=1
cd $MM
mkdir -p $LOGDIR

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

if [[ $STEPS == *2* ]]; then
    echo "step 2 (Paganin, gio) started  $(date)"
    LOG=$LOGDIR/gdata_step2.log
    # stitched size (rows, width) from tomdet, which sees /gdata
    SIZE=$(ssh tomdet "HDF5_USE_FILE_LOCKING=FALSE $PY_ENV/python -c \"import h5py; s=h5py.File('$DDIR/stitched.h5','r')['exchange/data'].shape; print(s[1], s[2])\"")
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
    LOG=$LOGDIR/gdata_step3.log
    gio_run $TC_ENV $MM/step8_fbp_fold.py --path $DDIR --data-dir $DDIR --filter $FILTER \
        --nzslab $NZSLAB --block-rows $BLOCK_ROWS $FBP_EXTRA > $LOG 2>&1
    check_log $LOG
    echo "step 3 done  $(date)"
fi
echo "finished: $DDIR/rec.h5  $(date)"
