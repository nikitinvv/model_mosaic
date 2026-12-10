#!/bin/bash
# overlap series 511..515 px: s4 L4 r1-r7 (rows 2000..2032) and s4 L5 r1-r7 (rows 1168..1200), 25% angles
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
# --- L5 tiles r3..r7 from the rescanned files (tomo4's own GPUs)
C="DARK_FROM=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L4_r1_0001.h5 DTHETA=0.0051416015625 ROWS='1168 1200' NGPUS=1 FW_SIGMA=1 FW_LEVEL=8"
eval $C NAME=marmoset_s4_L5_r3 FLAT_END=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L5_r4_0001.h5 GPU_OFFSET=0 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r3_z1168n.h5 bash run_tile.sh &
eval $C NAME=marmoset_s4_L5_r4 FLAT_END=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L5_r5_0001.h5 GPU_OFFSET=1 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r4_z1168n.h5 bash run_tile.sh &
eval $C NAME=marmoset_s4_L5_r5 FLAT_END=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L5_r6_0001.h5 EXTRA=\"'--segments 2 4 6 8'\" GPU_OFFSET=2 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r5_z1168n.h5 bash run_tile.sh &
eval $C NAME=marmoset_s4_L5_r6 FLAT_END=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L5_r7_0001.h5 GPU_OFFSET=3 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r6_z1168n.h5 bash run_tile.sh &
wait
eval $C NAME=marmoset_s4_L5_r7 FLAT_END=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L5_r8_0001.h5 GPU_OFFSET=0 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r7_z1168n.h5 bash run_tile.sh
$PY /tmp/sub4_gen.py test_s4_L5_r3_z1168n test_s4_L5_r4_z1168n test_s4_L5_r5_z1168n test_s4_L5_r6_z1168n test_s4_L5_r7_z1168n || exit 1
echo "L5 tiles ready $(date)"
# --- wait for the running L4 514 job to free tomo2/tomo5
until [ $(grep -c '^saved' /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/test_s4_L4_r1to7_overlaps.out) -ge 2 ] || grep -q FAILED /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/test_s4_L4_r1to7_overlaps.out; do sleep 30; done
run() {  # run LEVEL OV TFILES TAG HOSTS NP
  TEST=1 TFILES="$3" TAG=$4 OFFSET=$((4432 - $2)) CENTER=436 TILE_DX=0 ENERGY=50 DISTANCE=0.42 PIXEL=0.46e-6 ALPHA=5e-4     STEPS="1 2 3" HOSTS=$5 NP=$6 GIO_SERVERS=tomo4:2 NZ_GPU=1 PAGANIN_VT=256     STITCH_EXTRA="--match-overlap 501" FBP_EXTRA="--col-hp 501" NZSLAB=2 BLOCK_ROWS=32 bash run_L6_pipeline.sh
}
TF4=""; for r in 1 2 3 4 5 6 7; do TF4="$TF4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L4_r${r}_z2000_a25.h5"; done
TF5="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r1_z1168_a25.h5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r2_z1168_a25.h5"; for r in 3 4 5 6 7; do TF5="$TF5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r${r}_z1168n_a25.h5"; done
( for OV in 511 515; do run L4 $OV "$TF4" s4_L4_r1to7_z2000_a25_ov$OV tomo4:2,tomo2:3 5 && $PY /tmp/zoomslide_ov.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_a25_ov$OV/ $OV; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/series_L4.out 2>&1 &
( for OV in 513 511 512 514 515; do run L5 $OV "$TF5" s4_L5_r1to7_z1168_a25_ov$OV tomo4:2,tomo5:4 6; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/series_L5.out 2>&1 &
wait
echo "series done $(date)"
