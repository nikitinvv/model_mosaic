#!/bin/bash
# one worker of the L6 axis x overlap grid: takes jobs from the shared queue (mkdir lock),
# runs stitch + Paganin (3e-4) + FBP on HOSTS, draws the 50x figure; on failure releases the job and stops
# usage: L6_grid_worker.sh NAME HOSTS NP
NAME=$1; HOSTS=$2; NP=$3; [ -n "$4" ] && export UCX_TLS=$4    # e.g. rc,sm,self (tomo1: no DC transport)
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python; Q=/home/beams2/VNIKITIN/mosaic_runs/L6_grid_queue; G=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/figures_s4/L6_grid
TF=""; for r in 1 2 3 4 5 6 7; do TF="$TF /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/test_s4_L6_r${r}_z1168fp_a25.h5"; done
for AX in 438 437 439 436 440; do for OV in 513 512 514 511 515; do
  J=ax${AX}_ov${OV}
  mkdir $Q/$J.taken 2>/dev/null || continue
  echo "[$NAME] $J start $(date)"
  TAG=s4_L6_r1to7_z1168_fp_$J
  ST="1 2 3"; [ -f /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/$TAG/stitched.h5 ] && ST="2 3"   # stitch already done
  if TEST=1 TFILES="$TF" TAG=$TAG OFFSET=$((4432 - OV)) CENTER=$AX TILE_DX=0 ENERGY=50 DISTANCE=0.42 PIXEL=0.46e-6 ALPHA=3e-4        STEPS="$ST" HOSTS=$HOSTS NP=$NP GIO_SERVERS=tomo4:2 NZ_GPU=1 PAGANIN_VT=256        STITCH_EXTRA="--match-overlap 501" FBP_EXTRA="--col-hp 501" NZSLAB=2 BLOCK_ROWS=32 bash run_L6_pipeline.sh > $Q/$J.log 2>&1; then
    S=$(( 6*(4432-OV) + 4432 - AX + 1 - 27509 ))      # centre shift vs axis 438 / overlap 513
    REG="{\"A\":[$((29000+S)),$((30000+S))],\"B\":[$((42000+S)),$((21000+S))],\"C\":[$((40000+S)),$((40500+S))],\"D\":[$((21500+S)),$((29000+S))]}"
    $PY /tmp/zoom50x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/$TAG/rec.h5 "L6 ax$AX ov$OV a=3e-4" $G/s4_L6_$J.png "$REG" >> $Q/$J.log 2>&1 && touch $Q/$J.done
    echo "[$NAME] $J done $(date)"
  else
    echo "[$NAME] $J FAILED (see $Q/$J.log); releasing it and stopping"; rmdir $Q/$J.taken; exit 1
  fi
done; done
echo "[$NAME] no jobs left $(date)"
