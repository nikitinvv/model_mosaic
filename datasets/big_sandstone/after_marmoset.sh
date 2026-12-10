#!/bin/bash
# wait for the marmoset run to finish, then run the 64-slice sandstone test
REC=/data2/19BM/2026-11-Boyer-1026094_rec
MLOG=$REC/Marmoset_test_1612mm_vertical_full_180_186_stitched.log
until grep -q "finished:" $MLOG; do
    grep -q "FAILED" $MLOG && { echo "marmoset failed, not starting"; exit 1; }
    sleep 60
done
echo "marmoset done $(date); starting sandstone test"
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/big_sandstone
ROWS="2400 2464" OUT=$REC/big_sandstone_full_082_103_stitched/test_rows2400_2464 \
    HOSTS=tomo5:4 NGPUS=4 bash run_pipeline_sandstone.sh
