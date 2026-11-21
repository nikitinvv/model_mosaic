#!/bin/bash
# 8x8x8 binning of the marmoset rec.h5 into tiffs; run on tomodata2 (local disk)
M=/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x
cd $M/rec_bin8x8 2>/dev/null && {
    S=$(stat -c %s *.tiff | sort | uniq -c | sort -rn | head -1 | awk '{print $2}')
    for f in *.tiff; do [ "$(stat -c %s $f)" = "$S" ] || { echo "rm partial $f"; rm -f $f; }; done
    rm -f *.tmp
}
cd /home/beams2/VNIKITIN/mosaic_modeling/modeling
/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python bin_rec.py \
    $M/rec.h5 $M/rec_bin8x8 --bin 8 --workers ${WORKERS:-16}
