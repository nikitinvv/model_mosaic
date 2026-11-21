#!/bin/bash
# Mouse brain, scans 187-190: raw data -> 3D reconstruction.
#
#   step 1  stitch_fold.py --no-fold  dark/flat, dezinger, ring removal (fw),
#                                     stitch the 4 scans vertically
#                                     (180 deg scans, axis in the frame: no fold)
#   step 2  step7_paganin_large.py    Paganin phase retrieval
#   step 3  step8_fbp_fold.py         filtered back-projection (tomocupy),
#                                     axis taken from stitched.h5 (= CENTER)
#
# Run on tomo2:
#   bash run_pipeline_187_190.sh
#
# Any setting below can be given on the command line, for example a test
# on 64 slices with one machine:
#   ROWS="4200 4264" OUT=/data2/19BM/2026-11-Boyer-1026094_rec/test_mouse HOSTS=tomo5:4 NGPUS=4 bash run_pipeline_187_190.sh
# or only steps 2 and 3 with another Paganin alpha:
#   STEPS="2 3" ALPHA=1e-4 bash run_pipeline_187_190.sh

# ---------------------------- settings ----------------------------
RAW_DIR=${RAW_DIR:-/data2/19BM/2026-11-Boyer-1026094}
PREFIX=${PREFIX:-Mouse_1612mm_vertical_full_}
SCANS=${SCANS:-"187 188 189 190"}   # top to bottom
STEP=${STEP:-1891}            # rows between neighbouring scans
CENTER=${CENTER:-2548.5}      # rotation axis (as tomocupy --rotation-axis)
ENERGY=${ENERGY:-70}          # keV
PIXEL=${PIXEL:-1.9e-6}        # m
DISTANCE=${DISTANCE:-1.62}    # m
ALPHA=${ALPHA:-8e-5}          # Paganin alpha
FILTER=${FILTER:-ramp}        # FBP filter
OUT=${OUT:-/data2/19BM/2026-11-Boyer-1026094_rec/Mouse_1612mm_vertical_full_187_190_stitched}
ROWS=${ROWS:-}                # empty = all rows; "R0 R1" = only those rows
HOSTS=${HOSTS:-tomo5:4,tomo2:3,tomo3:2,tomo4:2}  # machine:number of GPUs
NGPUS=${NGPUS:-11}            # total number of GPUs in HOSTS
STEPS=${STEPS:-"1 2 3"}       # which steps to run
# ------------------------------------------------------------------

source "$(dirname "$0")/../../modeling/pipeline_common.sh"

if [[ $STEPS == *1* ]]; then
    # flats are taken before and after each scan (FlatFieldMode Both)
    stitch --scans $SCANS --step $STEP --no-fold --flats both
fi
if [[ $STEPS == *2* ]]; then
    paganin
fi
if [[ $STEPS == *3* ]]; then
    fbp
fi
echo "finished: $OUT/model_big1x/rec.h5  $(date)"
