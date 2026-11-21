#!/bin/bash
# full-resolution axis search (tomocupy try, double_fov pad, binning 0): GPU=n try_full.sh SCAN NSINO GUESS
s=$1; ns=$2; g=$3
O=/home/beams2/VNIKITIN/mosaic_runs/axes_full/${s}_$ns; rm -rf $O; mkdir -p $O
CUDA_VISIBLE_DEVICES=${GPU:-0} HDF5_USE_FILE_LOCKING=FALSE /home/beams/VNIKITIN/miniforge3/envs/tomocupy/bin/tomocupy recon --logs-home $O \
 --file-name /gdata/dm/2BM/2026-10/2026-10-Nikitin-0/data/Shoffstall_OsO4_mosaic/test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_${s}_fixed.h5 \
 --file-type double_fov --rotation-axis $g --center-search-width 8 --center-search-step 0.5 --binning 0 --nsino $ns --nsino-per-chunk 2 \
 --reconstruction-type try --fbp-filter shepp --out-path-name $O/try > $O/log.txt 2>&1
/home/beams/VNIKITIN/miniforge3/envs/tomocupy/bin/python /home/beams2/VNIKITIN/mosaic_modeling/datasets/shoffstall_OsO4/try_eval.py $O/try $O/montage.png 2>/dev/null \
 | sort -k6 -n | head -3 | awk -v t="$s nsino $ns" '{printf "%s: %s(%s) ", t, $2, $6} END {print ""}'
