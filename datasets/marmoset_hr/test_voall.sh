#!/bin/bash
# 32-row test: vo-all (remove_all_stripe) instead of fw -> stitch -> Paganin 5e-4 -> FBP
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
for r in 1 2; do
  NAME=marmoset_s2_L6_r$r DARK_FROM=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s2_L5_r1_0002.h5 FLAT_FROM=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s2_L5_r6_0001.h5   FLAT_END=none ROWS="1168 1200" NGPUS=1 GPU_OFFSET=$r EXTRA="--stripe vo-all --nz-gpu 1"   OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_L6_r${r}_voall.h5 bash run_tile.sh &
done
wait
TEST=1 T1=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_L6_r1_voall.h5 T2=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_L6_r2_voall.h5 TAG=L6_r12_test_voall STEPS="1 2 3"   ALPHA=5e-4 HOSTS=tomo4:6 NP=6 GIO_SERVERS=tomo4:2 NZ_GPU=1   PAGANIN_EXTRA="--vchunks 256 32 16280" NZSLAB=2 BLOCK_ROWS=128 bash run_L6_pipeline.sh
