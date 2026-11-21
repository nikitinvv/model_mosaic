#!/bin/bash
# rings > 1: own flats only (reacquired with each ring), no interpolation; r1: own -> r2 flats
# s4 L6 tiles r1-r4, r6, r7 (rows 1168..1200) on tomo4's GPUs, then 25% angle subsets; r5 waits for its rescan
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
C="DARK_FROM=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L4_r1_0001.h5 DTHETA=0.0051416015625 ROWS='1168 1200' NGPUS=1 FW_SIGMA=1 FW_LEVEL=8"
eval $C NAME=marmoset_s4_L6_r2 FLAT_END=none GPU_OFFSET=1 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L6_r2_z1168.h5 bash run_tile.sh &
eval $C NAME=marmoset_s4_L6_r3 FLAT_END=none GPU_OFFSET=2 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L6_r3_z1168.h5 bash run_tile.sh &
eval $C NAME=marmoset_s4_L6_r4 FLAT_END=none GPU_OFFSET=3 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L6_r4_z1168.h5 bash run_tile.sh &
wait
eval $C NAME=marmoset_s4_L6_r6 FLAT_END=none GPU_OFFSET=0 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L6_r6_z1168.h5 bash run_tile.sh &
eval $C NAME=marmoset_s4_L6_r7 FLAT_END=none GPU_OFFSET=1 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L6_r7_z1168.h5 bash run_tile.sh &
wait
/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python /tmp/sub4_gen.py test_s4_L6_r1_z1168 test_s4_L6_r2_z1168 test_s4_L6_r3_z1168 test_s4_L6_r4_z1168 test_s4_L6_r6_z1168 test_s4_L6_r7_z1168
echo "L6 tiles ready $(date)"
