#!/bin/bash
# Big sandstone full2, scans 104-121 (9 heights x 2 columns): raw -> reconstruction.
#   step 1: stitch + fold   step 2: Paganin   step 3: FBP
# Run on tomo2:  bash run_pipeline_sandstone2.sh
# Test:  ROWS="2400 2464" OUT=/data2/.../test HOSTS=tomo5:4 NGPUS=4 bash run_pipeline_sandstone2.sh

# ---------------------------- settings ----------------------------
RAW_DIR=${RAW_DIR:-/data2/19BM/2026-11-Boyer-1026094}
PREFIX=${PREFIX:-big_sandstone_full2_}
CENTER=${CENTER:-943}         # rotation axis (tomocupy); 1 px left of full (find_center_pairs.py)
ENERGY=${ENERGY:-70}          # keV
PIXEL=${PIXEL:-1.889e-6}      # m
DISTANCE=${DISTANCE:-0.6}     # m
ALPHA=${ALPHA:-1e-4}          # Paganin alpha
FILTER=${FILTER:-ramp}        # FBP filter
NZSLAB=2                      # slices per FBP call (the data is wide)
FBP_EXTRA=${FBP_EXTRA:-"--block-rows 128"}  # paganin.h5 chunks span ~750 rows; read 128 (~2 x 80 GB RAM per rank)
OUT=${OUT:-/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched}
ROWS=${ROWS:-}                # empty = all rows; "R0 R1" = only those rows
HOSTS=${HOSTS:-tomo5:4,tomo2:3,tomo3:2,tomo4:2}  # machine:number of GPUs
NGPUS=${NGPUS:-11}            # total number of GPUs in HOSTS
STEPS=${STEPS:-"1 2 3"}       # which steps to run

# scan:row:column of each scan in the stitched image (pixels), measured
# with find_overlap.py (measure_overlaps.sh, overlaps.log)
TILES="104:0:0      105:0:3176
       106:2117:0   107:2117:3176
       108:4234:0   109:4234:3176
       110:6351:0   111:6351:3176
       112:8468:0   113:8468:3176
       114:10586:0  115:10586:3176
       116:12703:0  117:12703:3176
       118:14820:0  119:14820:3176
       120:16938:0  121:16938:3176"
# bright ratio per scan: 0.617 inner, 1 outer (as big_sandstone)
BRIGHT="0.617 1  0.617 1  0.617 1  0.617 1  0.617 1
        0.617 1  0.617 1  0.617 1  0.617 1"
THETA="0 359.9118"            # angles (the files store zeros)
# ------------------------------------------------------------------

source "$(dirname "$0")/../../modeling/pipeline_common.sh"

if [[ $STEPS == *1* ]]; then
    stitch --tiles $TILES --bright-ratio $BRIGHT --theta $THETA
fi
if [[ $STEPS == *2* ]]; then
    paganin
fi
if [[ $STEPS == *3* ]]; then
    fbp
fi
echo "finished: $OUT/model_big1x/rec.h5  $(date)"
