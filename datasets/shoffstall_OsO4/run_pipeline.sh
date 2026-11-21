#!/bin/bash
# Shoffstall OsO4 nerve, 2-BM 2026-11, vertical mosaic of 5 off-axis 360 deg scans
# (test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_056..060, 7415 x 4852 x 6464 each):
# raw -> one stitched reconstruction.
#
#   step 0  fix2bm_prepass.py       2-BM flat fix, per scan and projection: eigenflat
#                                   weights + tilted stripe profiles (needs whole frames)
#   step 1  stitch_fold.py          dezinger, dynamic flat field + tilted destripe (--fix2bm),
#                                   fw rings, axis tilt + per-scan axis shift, stitch the
#                                   5 scans vertically, fold 360 -> 180 deg
#   step 2  step7_paganin_large.py  Paganin
#   step 3  step8_fbp_fold.py       FBP (tomocupy)
#
# Input: the corrected copies *_fixed.h5 (fix_re_files.py: stale angles repaired,
# missing frames interpolated, flats = own 20 + next scan's 20 as end flats).
#
#   bash run_pipeline.sh                                   # everything
#   ROWS="4300 4620" OUT=/data2/.../test STEPS="1 2 3" bash run_pipeline.sh   # test slab
#   STEPS=0 bash run_pipeline.sh                           # pre-pass only

# ---------------------------- settings ----------------------------
RAW_DIR=${RAW_DIR:-/data2/2BM/2026-11-Shoffstall-1022825}
PREFIX=${PREFIX:-test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_}
SUFFIX=${SUFFIX:-_fixed}
SCANS=${SCANS:-"056 057 058 059 060"}   # top to bottom of the sample (stage y -9.0 .. 3.4 mm)
STEP=${STEP:-4432}            # rows between scans: 3.1 mm stage step / 0.6994 um (nominal;
                              # find_overlap.py found no reliable match in the ~420-row overlap)
# rotation axis: one tilted line across the whole mosaic, measured with tomocupy try
# reconstructions at 10%/90% height of every scan (axis +4.8 px over 3882 rows) and
# between scans (+~6 px per scan): slope 0.0013 column/row.  Each tile is rotated so
# the axis is vertical and shifted so it lands on CENTER.
AXIS_SLOPE=${AXIS_SLOPE:-0.0013}
CENTER=${CENTER:-449}         # common axis (tomocupy convention) after the shifts
TILE_AXES=${TILE_AXES:-"437.2 443.0 448.7 454.5 460.3"}   # per-scan axis at mid-height
FIX2BM=${FIX2BM:-1}           # 1 = 2-BM flat fix (steps 0, 1), 0 = flats own -> next
FW_SIGMA=${FW_SIGMA:-1}
FW_LEVEL=${FW_LEVEL:-8}
DEZINGER=${DEZINGER:-5}
DEZINGER_THR=${DEZINGER_THR:-5000}  # counts above the local median (data scaled to 16 bit, flat ~15000)
ENERGY=${ENERGY:-30}          # keV
PIXEL=${PIXEL:-0.6994e-6}     # m
DISTANCE=${DISTANCE:-0.3}     # m
ALPHA=${ALPHA:-1e-3}          # Paganin alpha
FILTER=${FILTER:-shepp}       # FBP filter
OUT=${OUT:-/data2/2BM/2026-11-Shoffstall-1022825_rec_vn/OsO4_mosaic_056_060}
ROWS=${ROWS:-}                # empty = all rows; "R0 R1" = only those rows
HOSTS=${HOSTS:-tomo5:4,tomo4:4,tomo2:3}  # machine:number of GPUs
NGPUS=${NGPUS:-11}
STEPS=${STEPS:-"0 1 2 3"}
# ------------------------------------------------------------------

source "$(dirname "$0")/../../modeling/pipeline_common.sh"

# tile dx = CENTER - axis of the tile
DXS=$(python -c "print(' '.join(f'{$CENTER - float(c):.2f}' for c in '$TILE_AXES'.split()))")
SCANS_INT=$(for s in $SCANS; do echo -n "$((10#$s)) "; done)

if [[ $STEPS == *0* && $FIX2BM == 1 ]]; then
    echo "step 0 (2-BM flat pre-pass) started  $(date)"
    LOG=$OUT/step0.log
    A0="--raw-dir $RAW_DIR --prefix $PREFIX --suffix $SUFFIX --scans $SCANS_INT --path $OUT \
        --neigen 2 --nblocks 16 --sigma 60"
    python fix2bm_prepass.py $A0 --init > $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
    on_all_gpus python fix2bm_prepass.py $A0 --worker >> $LOG 2>&1
    python fix2bm_prepass.py $A0 --finish >> $LOG 2>&1 || { echo "FAILED, see $LOG"; exit 1; }
    check_log $LOG
    echo "step 0 done  $(date)"
fi
if [[ $STEPS == *1* ]]; then
    FIXOPT=""
    [ $FIX2BM == 1 ] && FIXOPT="--fix2bm $OUT/fix2bm"
    stitch --scans $SCANS_INT --step $STEP --suffix $SUFFIX --flats both $FIXOPT \
           --axis-slope $AXIS_SLOPE --tile-dx $DXS \
           --dezinger $DEZINGER --dezinger-threshold $DEZINGER_THR \
           --fw-sigma $FW_SIGMA --fw-level $FW_LEVEL
fi
if [[ $STEPS == *2* ]]; then
    paganin
fi
if [[ $STEPS == *3* ]]; then
    fbp
fi
echo "finished: $OUT/model_big1x/rec.h5  $(date)"
