#!/bin/bash
# all s4 tiles with the time-sorted flat pool (every projection between the flat sets just before/after it),
# then axis 436..440 (overlap 513) for L4 and L5 with the 4x64 figures into figures_s4
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python; F=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/figures_s4
POOL="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L[4-7]_r*_[0-9][0-9][0-9][0-9].h5"
tile() {  # tile LEVEL RING ROWS SUFFIX GPU
  NAME=marmoset_s4_$1_r$2 DARK_FROM=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/marmoset_s4_L4_r1_0001.h5 DTHETA=0.0051416015625 NGPUS=1 FW_SIGMA=1 FW_LEVEL=8   FLAT_POOL="$POOL" ROWS="$3" GPU_OFFSET=$5 OUT=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_$1_r$2_$4.h5 bash run_tile.sh
}
LIST="L4:1 L4:2 L4:3 L4:4 L4:5 L4:6 L4:7 L5:1 L5:2 L5:3 L5:4 L5:5 L5:6 L5:7 L6:1 L6:2 L6:3 L6:4 L6:6 L6:7"
g=0
for it in $LIST; do
  L=${it%:*}; r=${it#*:}
  if [ $L = L4 ]; then rows="2000 2032"; suf=z2000fp; else rows="1168 1200"; suf=z1168fp; fi
  tile $L $r "$rows" $suf $g &
  g=$(( (g + 1) % 4 )); [ $g -eq 0 ] && wait
done
wait
$PY /tmp/sub4_gen.py $(for it in $LIST; do L=${it%:*}; r=${it#*:}; [ $L = L4 ] && s=z2000fp || s=z1168fp; echo test_s4_${L}_r${r}_$s; done) || exit 1
echo "flat-pool tiles ready $(date)"
run() {  # run AXIS TFILES TAG HOSTS NP
  TEST=1 TFILES="$2" TAG=$3 OFFSET=3919 CENTER=$1 TILE_DX=0 ENERGY=50 DISTANCE=0.42 PIXEL=0.46e-6 ALPHA=5e-4     STEPS="1 2 3" HOSTS=$4 NP=$5 GIO_SERVERS=tomo4:2 NZ_GPU=1 PAGANIN_VT=256     STITCH_EXTRA="--match-overlap 501" FBP_EXTRA="--col-hp 501" NZSLAB=2 BLOCK_ROWS=32 bash run_L6_pipeline.sh
}
TF4=""; TF5=""; for r in 1 2 3 4 5 6 7; do TF4="$TF4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L4_r${r}_z2000fp_a25.h5"; TF5="$TF5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L5_r${r}_z1168fp_a25.h5"; done
rm -f $F/s4_L*_r1to7_axis43[45].png $F/s4_L4_r1to7_overlap51*.png
( for AX in 436 437 438 439 440; do run $AX "$TF4" s4_L4_r1to7_z2000_fp_ax$AX tomo4:2,tomo2:3 5 &&     $PY /tmp/zoom64x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_fp_ax$AX/rec.h5 "L4 axis $AX" $F/s4_L4_r1to7_axis$AX.png '{"A":[27600,28080],"B":[39300,23300],"C":[36000,37500],"D":[22500,27500]}'; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/fp_L4.out 2>&1 &
( for AX in 436 437 438 439 440; do run $AX "$TF5" s4_L5_r1to7_z1168_fp_ax$AX tomo4:2,tomo5:4 6 &&     $PY /tmp/zoom64x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L5_r1to7_z1168_fp_ax$AX/rec.h5 "L5 axis $AX" $F/s4_L5_r1to7_axis$AX.png '{"A":[28500,28000],"B":[39500,22500],"C":[36000,38500],"D":[21000,27000]}'; done ) > /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/fp_L5.out 2>&1 &
wait; echo "all done $(date)"
