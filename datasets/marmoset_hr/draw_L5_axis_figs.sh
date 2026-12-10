#!/bin/bash
# draw the L5 axis-series slide figures as each reconstruction finishes
for AX in 434 435 437 438; do
  R=/home/beams2/VNIKITIN/mosaic_runs/marmoset_hr_s4_L5_r1to7_z1168_a25_ax$AX/step3.log
  until grep -q -a "wrote 32 slices" $R 2>/dev/null; do sleep 30; done
  /home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python /tmp/zoomslide_lbl.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L5_r1to7_z1168_a25_ax$AX/ "axis $AX" axis$AX s4_L5_r1to7 '{"A: tissue at the axis":[28500,28000,"tab:red"],"B: blob, middle rings":[39500,22500,"tab:orange"]}'
done
