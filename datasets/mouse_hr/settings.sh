#!/bin/bash
# mouse_brain_hr_mosaic settings, sourced by ready_levels.sh and the run_*.pbs scripts.
# 16 levels (Y) x 3 rings (X), 360 deg tiles, 20480 angles (5 ring-3 corner tiles have 2048: interpolated onto the grid).
# Stacking order top -> bottom of the stitched volume.  After the row flip of combine_tile, level i+1 appears ABOVE level i
# (measured on L03/L04: shift -2020 px), so the highest level goes on top: DESCENDING.
LEVELS="16 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1"
RINGS="1 2 3"
ANGLE_STEP=1              # 1 = all angles
# Measured on L03/L04 (same for all rings): axis raw column 585.5, ring shift 3777 px, level shift ~2018 px.
# Raw ring 2 lies right of ring 1 and the axis is at the left of ring 1 -> tiles WITHOUT horizontal flip (as sandstone_hr).
TILE_EXTRA="--no-hflip"
AXIS=586                  # rotation axis column in the stitched image (tomocupy convention; the fold code takes AXIS-1)
OVERLAP=656               # px between neighbouring rings   (W - ring shift 3776; measured on levels 2-8: 3775.8)
VOVERLAP=351              # px between neighbouring levels  (H - level shift 2017; measured on levels 2-9: median 2016.5, +-3 per level)
H=2368; W=4432            # frame rows, columns
PIXEL=0.461e-6            # m (nominal 0.456 um; 1.7415 mm ring step / 3777 px)
DTHETA=0.017578125        # deg = 360 / 20480 = 400 encoder counts
# Paganin / FBP: only needed after the tiles (step 2 on).  TODO confirm before run_mouse_hr.pbs
ENERGY=70                 # keV (confirmed)
DISTANCE=0.25             # m (sample-detector, from the user; the files say 550 = detector z, not the propagation distance)
ALPHA=5e-4                # confirmed
TILE_NZ=16                # rows per tile slab
TILE_RPR=0                # ranks per tile (0 = ranks / tiles)
MATCH_FOLD=51
BAND_ROWS=2048
SP_BLOCK=16
EXCLUDE_NODES=""
FBP_FILTER=ramp
FBP_PPN=4
FILLERS="1_3 2_3 3_3 15_3 16_3"   # level_ring of the 2048-angle tiles (no tissue)
RAW=/eagle/APS_IRI/imaging/19BM/2026-11/2026-11-Nikitin-1026094/data
# VARIANT=fw2 (qsub -v VARIANT=fw2 ...): a separate folder mouse_hr_fw2 (own tiles + recs) with the tile ring filter at sigma 2.
# Scripts and jobs/ always stay in mouse_hr.
JOBS=/eagle/APS_IRI/vnikitin/mouse_hr/jobs
BASE=/eagle/APS_IRI/vnikitin/mouse_hr${VARIANT:+_$VARIANT}
OUT=$BASE          # /eagle/.../analysis is read-only for this account
FW_SIGMA=2         # tile ring filter (Fourier-wavelet) sigma (was 1); level FW_LEVEL (default 8)
ALPHA=2e-3         # Paganin alpha (was 5e-4): blur ~4.6 px instead of 9.2; larger alpha = weaker smoothing
CODE=/eagle/APS_IRI/vnikitin/marmoset_s4_alcf/code
TILES_FROM=""
STATS_AXIS=""

# raw file of level L ring r: mouse_brain_hr_mosaic_L<LL>_r<r>_s1_001.h5  (tile name = without _001.h5)
tile_name() { printf 'mouse_brain_hr_mosaic_L%02d_r%d_s1' $1 $2; }
DARK_FROM="--dark-from $RAW/mouse_brain_hr_mosaic_L01_r3_s1_001.h5"      # only this scan has darks (10)
FLAT_POOL="--flat-pool $RAW/mouse_brain_hr_mosaic_L*_r*_s1_[0-9][0-9][0-9].h5"   # 20 flats at the start of every scan, blended in time
