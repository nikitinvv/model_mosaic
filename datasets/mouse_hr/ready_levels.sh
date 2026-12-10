#!/bin/bash
# Prints the levels whose three tiles can be built now: all three raw files complete AND the scan after each of them
# finished too (its flats are blended in; the very last scan needs only itself).  Levels already tiled are left out.
JOBS=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
source $JOBS/settings.sh
mapfile -t ORD < <(awk '{print $1"_"$2}' $JOBS/order.txt)          # scan order
size_ok() {                                                       # level ring: file complete? (full 430.6 GB, filler 43.4 GB)
  local f=$RAW/$(tile_name $1 $2)_001.h5 thr=430000000000
  case " $FILLERS " in *" $1_$2 "*) thr=43000000000;; esac
  [ -f "$f" ] && [ $(stat -c %s "$f") -ge $thr ]
}
tile_ready() {
  size_ok $1 $2 || return 1
  local i n; for i in "${!ORD[@]}"; do [ "${ORD[$i]}" = "$1_$2" ] && break; done
  n=${ORD[$((i + 1))]}; [ -z "$n" ] || size_ok ${n%_*} ${n#*_}
}
for L in $(echo $LEVELS | tr ' ' '\n' | sort -n); do     # ascending: the tile job builds the lowest ready levels first
  ok=1; made=1
  for r in $RINGS; do tile_ready $L $r || ok=0; [ -f $OUT/tiles/L${L}_r$r.h5 ] || made=0; done
  [ $made = 1 ] && continue
  [ $ok = 1 ] && echo $L
done
