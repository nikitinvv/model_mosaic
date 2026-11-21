#!/bin/bash
# Wait for the marmoset FBP (step8 on the Marmoset folder) to finish, then
# run Mouse step 3 (FBP) for the alpha 4e-4 folder.  Both FBPs need most of
# each GPU's memory, so they cannot share the GPUs.
N=/data2/19BM/2026-11-Boyer-1026094_rec/Mouse_1612mm_vertical_full_187_190_stitched_alpha4e-4
echo "waiting for the marmoset FBP  $(date)"
while pgrep -u "$USER" -f "step8_fbp_fold.py --path /data2/19BM/2026-11-Boyer-1026094_rec/Marmoset" > /dev/null; do
    sleep 60
done
echo "marmoset FBP finished, starting Mouse step 3  $(date)"
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/mouse
STEPS="3" OUT=$N bash run_pipeline_187_190.sh
