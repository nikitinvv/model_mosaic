#!/bin/bash
# copy every s4 slide figure into one folder; keep collecting until the 8 axis-series figures exist
F=/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/figures_s4; mkdir -p $F
for i in $(seq 1 240); do
  for p in /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/s4_L*_r1to7_*/s4_L*_r1to7_slice16_zooms_slide_*.png; do
    [ -f "$p" ] || continue
    b=$(basename $p); lvl=${b:0:5}; tag=${b##*_zooms_slide_}
    case $tag in ov51*) dst=${lvl}_r1to7_overlap${tag#ov};; axis*) dst=${lvl}_r1to7_axis${tag#axis};; *) dst=$b;; esac
    [ "$p" -nt "$F/$dst" ] && cp "$p" "$F/$dst"
  done
  [ $(ls $F/*axis43[4578]* 2>/dev/null | wc -l) -ge 8 ] && break
  sleep 60
done
