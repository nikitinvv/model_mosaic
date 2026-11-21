#!/bin/bash
PY=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python; F=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/figures_s4
d4() { $PY /tmp/zoom64x4.py $1/rec.h5 "$2" $F/$3 '{"A":[27600,28080],"B":[39300,23300],"C":[36000,37500],"D":[22500,27500]}'; }
d5() { $PY /tmp/zoom64x4.py $1/rec.h5 "$2" $F/$3 '{"A":[28500,28000],"B":[39500,22500],"C":[36000,38500],"D":[21000,27000]}'; }
d5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L5_r1to7_z1168_a25_ov513 "L5 axis 436" s4_L5_r1to7_axis436.png
d4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_a25 "L4 axis 436" s4_L4_r1to7_axis436.png
for ax in 434 435 437 438; do d4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_a25_ax$ax "L4 axis $ax" s4_L4_r1to7_axis$ax.png; d5 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L5_r1to7_z1168_a25_ax$ax "L5 axis $ax" s4_L5_r1to7_axis$ax.png; done
d4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_a25 "L4 overlap 513" s4_L4_r1to7_overlap513.png
for ov in 512 514; do d4 /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L4_r1to7_z2000_a25_ov$ov "L4 overlap $ov" s4_L4_r1to7_overlap$ov.png; done
echo all done
