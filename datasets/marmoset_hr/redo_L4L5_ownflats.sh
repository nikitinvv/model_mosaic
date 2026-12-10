#!/bin/bash
# L4/L5 rings 2-7 rebuilt with own flats only (rule: rings > 1 use only their own, reacquired flats);
# then axis 436..440 (overlap 513) for both levels and the 4x64 figures into figures_s4
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python; F=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/figures_s4
C="DARK_FROM=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L4_r1_0001.h5 DTHETA=0.0051416015625 NGPUS=1 FW_SIGMA=1 FW_LEVEL=8 FLAT_END=none"
tile() {  # tile LEVEL RING ROWS SUFFIX GPU [EXTRA]
  eval $C NAME=marmoset_s4_$1_r$2 ROWS=\"'$3'\" GPU_OFFSET=$5 EXTRA=\"'$6'\" OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_$1_r$2_$4.h5 bash run_tile.sh
}
tile L4 2 "2000 2032" z2000of 0 & tile L4 3 "2000 2032" z2000of 1 & tile L4 4 "2000 2032" z2000of 2 & tile L4 5 "2000 2032" z2000of 3 & wait
tile L4 6 "2000 2032" z2000of 0 & tile L4 7 "2000 2032" z2000of 1 & tile L5 2 "1168 1200" z1168of 2 & tile L5 3 "1168 1200" z1168of 3 & wait
tile L5 4 "1168 1200" z1168of 0 & tile L5 5 "1168 1200" z1168of 1 "--segments 2 4 6 8" & tile L5 6 "1168 1200" z1168of 2 & tile L5 7 "1168 1200" z1168of 3 & wait
$PY /tmp/sub4_gen.py $(for r in 2 3 4 5 6 7; do echo test_s4_L4_r${r}_z2000of test_s4_L5_r${r}_z1168of; done) || exit 1
echo "own-flat tiles ready $(date)"
run() {  # run AXIS TFILES TAG HOSTS NP
  TEST=1 TFILES="$2" TAG=$3 OFFSET=3919 CENTER=$1 TILE_DX=0 ENERGY=50 DISTANCE=0.42 PIXEL=0.46e-6 ALPHA=5e-4     STEPS="1 2 3" HOSTS=$4 NP=$5 GIO_SERVERS=tomo4:2 NZ_GPU=1 PAGANIN_VT=256     STITCH_EXTRA="--match-overlap 501" FBP_EXTRA="--col-hp 501" NZSLAB=2 BLOCK_ROWS=32 bash run_L6_pipeline.sh
}
TF4="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L4_r1_z2000_a25.h5"; for r in 2 3 4 5 6 7; do TF4="$TF4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L4_r${r}_z2000of_a25.h5"; done
TF5="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r1_z1168_a25.h5"; for r in 2 3 4 5 6 7; do TF5="$TF5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r${r}_z1168of_a25.h5"; done
rm -f $F/s4_L4_r1to7_axis43[45].png $F/s4_L5_r1to7_axis43[45].png
( for AX in 436 437 438 439 440; do run $AX "$TF4" s4_L4_r1to7_z2000_of_ax$AX tomo4:2,tomo2:3 5 &&     $PY /tmp/zoom64x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_of_ax$AX/rec.h5 "L4 axis $AX" $F/s4_L4_r1to7_axis$AX.png '{"A":[27600,28080],"B":[39300,23300],"C":[36000,37500],"D":[22500,27500]}'; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/of_L4.out 2>&1 &
( for AX in 436 437 438 439 440; do run $AX "$TF5" s4_L5_r1to7_z1168_of_ax$AX tomo4:2,tomo5:4 6 &&     $PY /tmp/zoom64x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L5_r1to7_z1168_of_ax$AX/rec.h5 "L5 axis $AX" $F/s4_L5_r1to7_axis$AX.png '{"A":[28500,28000],"B":[39500,22500],"C":[36000,38500],"D":[21000,27000]}'; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/of_L5.out 2>&1 &
wait; echo "all done $(date)"
