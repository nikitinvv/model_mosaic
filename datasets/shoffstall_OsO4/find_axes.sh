#!/bin/bash
# Rotation axis of every scan at 10% and 90% height (tomocupy try reconstructions,
# binning 2, entropy), then one fit: axis(row) = a_k + slope * (row - mid), with the
# slope shared by all scans (axis tilt) -> AXIS_SLOPE, TILE_AXES, CENTER for run_pipeline.sh.
#   bash find_axes.sh                       # defaults below
#   GUESS=440 STEPAX=6 SCANS="056 057" bash find_axes.sh
RAW_DIR=${RAW_DIR:-/data2/2BM/2026-11-Shoffstall-1022825}
PREFIX=${PREFIX:-test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_}
SUFFIX=${SUFFIX:-_fixed}
SCANS=${SCANS:-"056 057 058 059 060"}
GUESS=${GUESS:-440}          # axis of the first scan (unbinned)
STEPAX=${STEPAX:-6}          # expected axis change per scan
WIDTH=${WIDTH:-16}           # search +- (unbinned)
HOSTS=${HOSTS:-"tomo5:4 tomo4:4 tomo2:2"}
OUT=${OUT:-/data2/2BM/2026-11-Shoffstall-1022825_rec_vn/axes}
TC=/home/beams/VNIKITIN/miniforge3/envs/tomocupy/bin
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p $OUT
# job list: scan nsino guess
JOBS=(); k=0
for s in $SCANS; do g=$(python3 -c "print(round($GUESS + $STEPAX * $k))"); JOBS+=("$s 0.1 $g" "$s 0.9 $g"); k=$((k+1)); done
SLOTS=(); for h in $HOSTS; do for ((g=0; g<${h#*:}; g++)); do SLOTS+=("${h%:*} $g"); done; done
run() {  # host gpu scan nsino guess
  local o=$OUT/$3_$4
  ssh -o BatchMode=yes $1 "rm -rf $o; mkdir -p $o; CUDA_VISIBLE_DEVICES=$2 $TC/tomocupy recon --logs-home $o \
    --file-name $RAW_DIR/$PREFIX$3$SUFFIX.h5 --file-type double_fov --rotation-axis $5 \
    --center-search-width $WIDTH --center-search-step 0.25 --binning 2 --nsino $4 \
    --reconstruction-type try --fbp-filter shepp --out-path-name $o/try > $o/log.txt 2>&1
    $TC/python $HERE/try_eval.py $o/try $o/montage.png | sort -k6 -n | head -1 | awk '{print \$2}' > $o/best.txt"
}
for ((i=0; i<${#JOBS[@]}; i+=${#SLOTS[@]})); do
  for ((j=0; j<${#SLOTS[@]} && i+j<${#JOBS[@]}; j++)); do run ${SLOTS[$j]} ${JOBS[$((i+j))]} & done; wait
done
python3 - "$OUT" $SCANS <<'PY'
import sys, numpy as np
out, scans = sys.argv[1], sys.argv[2:]
H = 4852; r = {0.1: int(0.1 * (H - 1)), 0.9: int(0.9 * (H - 1))}   # tomocupy nsino -> row
rows, cols, sid = [], [], []
for k, s in enumerate(scans):
    for ns in (0.1, 0.9):
        c = float(open(f"{out}/{s}_{ns}/best.txt").read())
        rows.append(r[ns] - (H - 1) / 2); cols.append(c); sid.append(k)
        print(f"scan {s} nsino {ns}: axis {c}")
rows, cols, sid = map(np.array, (rows, cols, sid))
A = np.zeros((len(rows), len(scans) + 1)); A[np.arange(len(rows)), sid] = 1; A[:, -1] = rows
sol, *_ = np.linalg.lstsq(A, cols, rcond=None)
ax, slope = sol[:-1], sol[-1]
print(f"\nAXIS_SLOPE={slope:.5f}   # {np.degrees(np.arctan(slope)):.4f} deg")
print('TILE_AXES="' + " ".join(f"{a:.1f}" for a in ax) + '"')
print(f"CENTER={int(round(np.mean(ax)))}")
print("residuals (px):", np.round(cols - A @ sol, 2))
PY
