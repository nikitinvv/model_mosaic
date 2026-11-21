#!/bin/bash
# seam-ring tests on the s4 L5 r1+r2 middle slab (25% angles)
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
C="TEST=1 T1=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r1_z1168_a25.h5 T2=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r2_z1168_a25.h5 OFFSET=3919 CENTER=436 TILE_DX=0 ENERGY=50 DISTANCE=0.42 PIXEL=0.46e-6 ALPHA=5e-4 HOSTS=tomo4:4,tomo2:3 NP=7 GIO_SERVERS=tomo4:4 NZ_GPU=1 PAGANIN_EXTRA='--vchunks 256 32 15832' NZSLAB=2 BLOCK_ROWS=128"
# A: col-hp only, on the existing stitch
for w in 101 501; do eval $C TAG=s4_L5_r12_test_a25 STEPS=3 FBP_EXTRA=\"--col-hp $w --out rec_colhp$w.h5\" bash run_L6_pipeline.sh; done
# B: brightness matching in the stitch
eval $C TAG=s4_L5_r12_test_a25_mo STEPS=\"'1 2 3'\" STITCH_EXTRA=\"--match-overlap 501\" bash run_L6_pipeline.sh
# C: B + col-hp
for w in 101 501; do eval $C TAG=s4_L5_r12_test_a25_mo STEPS=3 FBP_EXTRA=\"--col-hp $w --out rec_colhp$w.h5\" bash run_L6_pipeline.sh; done
