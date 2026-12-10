#!/bin/bash
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python; F=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/figures_s4
for AX in 436 437 438 439 440; do
  $PY /tmp/zoom50x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_fp_ax$AX/rec.h5 "L4 axis $AX" $F/s4_L4_r1to7_axis$AX.png '{"A":[27600,28080],"B":[39300,23300],"C":[36000,37500],"D":[22500,27500]}'
  $PY /tmp/zoom50x4.py /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L5_r1to7_z1168_fp_ax$AX/rec.h5 "L5 axis $AX" $F/s4_L5_r1to7_axis$AX.png '{"A":[28500,28000],"B":[39500,22500],"C":[36000,38500],"D":[21000,27000]}'
done; echo redraw done
