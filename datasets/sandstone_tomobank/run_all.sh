#!/bin/bash
# Raw scans -> rec12 for the Berea sandstone data, on one GPU.
#   RAW   folder with big_sandstone_full_NNN[_binBxB].h5 and big_sandstone_full2_NNN[_binBxB].h5
#   OUT   output folder
#   BIN   1 (full resolution), 2 or 4 (binned raw files)
# Example:  RAW=/data/tomobank OUT=/scratch/sandstone BIN=4 bash run_all.sh
set -e
RAW=${RAW:?set RAW}
OUT=${OUT:?set OUT}
BIN=${BIN:-4}
cd "$(dirname "$0")"

for S in full full2; do
    python stitch.py --series $S --raw-dir $RAW --out $OUT/bin$BIN/$S --bin $BIN
    python paganin.py --out $OUT/bin$BIN/$S
    python fbp.py --out $OUT/bin$BIN/$S
    rm -f $OUT/bin$BIN/$S/stitched.h5          # intermediate, as large as paganin.h5
done
python join.py register --full $OUT/bin$BIN/full/rec.h5 --full2 $OUT/bin$BIN/full2/rec.h5
python join.py build --full $OUT/bin$BIN/full/rec.h5 --full2 $OUT/bin$BIN/full2/rec.h5 \
    --out $OUT/bin$BIN/rec12.h5
