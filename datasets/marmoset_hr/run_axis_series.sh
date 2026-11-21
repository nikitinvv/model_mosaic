#!/bin/bash
# axis series 434,435,437,438 (overlap 513): s4 L4 r1-r7 rows 2000..2032 (tomo2), s4 L5 r1-r7 rows 1168..1200 (tomo5)
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
run() {  # run AXIS TFILES TAG HOSTS NP
  TEST=1 TFILES="$2" TAG=$3 OFFSET=3919 CENTER=$1 TILE_DX=0 ENERGY=50 DISTANCE=0.42 PIXEL=0.46e-6 ALPHA=5e-4     STEPS="1 2 3" HOSTS=$4 NP=$5 GIO_SERVERS=tomo4:2 NZ_GPU=1 PAGANIN_VT=256     STITCH_EXTRA="--match-overlap 501" FBP_EXTRA="--col-hp 501" NZSLAB=2 BLOCK_ROWS=32 bash run_L6_pipeline.sh
}
TF4=""; for r in 1 2 3 4 5 6 7; do TF4="$TF4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L4_r${r}_z2000_a25.h5"; done
TF5="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r1_z1168_a25.h5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r2_z1168_a25.h5"; for r in 3 4 5 6 7; do TF5="$TF5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r${r}_z1168n_a25.h5"; done
( for AX in 434 435 437 438; do run $AX "$TF4" s4_L4_r1to7_z2000_a25_ax$AX tomo4:2,tomo2:3 5 &&     $PY /tmp/zoomslide_lbl.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_a25_ax$AX/ "axis $AX" axis$AX s4_L4_r1to7; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/axis_L4.out 2>&1 &
( while kill -0 2269981 2>/dev/null; do sleep 20; done      # the running L5 overlap-513 / axis-436 job
  for AX in 434 435 437 438; do run $AX "$TF5" s4_L5_r1to7_z1168_a25_ax$AX tomo4:2,tomo5:4 6; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/axis_L5.out 2>&1 &
wait; echo "axis series done $(date)"
