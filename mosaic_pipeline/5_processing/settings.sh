#!/bin/bash
# mouse_brain2_hr (rescan, longer propagation distance, sparse-angle plan 32000/3200): tiles only for now.
LEVELS="16 15 14 13 12 11 10 9 8 7 6 5 4 3 2 1"   # stacking top -> bottom (same as mouse_hr)
RINGS="1 2 3"
ANGLE_STEP=1
TILE_EXTRA="--no-hflip"
AXIS=612                  # measured (NCC, L1-L3 ring 1: 611.5, 612.0, 611.0); must be an integer for --stats
OVERLAP=636               # W - ring shift (mean 3795.6 over L3,L5,L9,L13)
VOVERLAP=342              # H - level shift ~2026.5
H=2368; W=4432
PIXEL=0.459e-6            # m: ring step 1.742 mm / 3795.6 px (level step 0.930 mm / 2026.5 px agrees)
DTHETA=0.01125            # 360/32000 deg = 256 counts; sparse segments are linearly interpolated onto this grid
ENERGY=70
DISTANCE=0.50              # m: detector z 800 mm (was 550 mm = 0.25 m) -> 0.25 + 0.25
ALPHA=2e-3
TILE_NZ=16; TILE_RPR=0; MATCH_FOLD=51; BAND_ROWS=2048; SP_BLOCK=16; EXCLUDE_NODES=""
FBP_FILTER=ramp; FBP_PPN=4
FW_SIGMA=2
RAW=/eagle/APS_IRI/imaging/19BM/2026-11/2026-11-Nikitin-1026094/data
JOBS=/eagle/APS_IRI/vnikitin/mouse2_hr/jobs
BASE=/eagle/APS_IRI/vnikitin/mouse2_hr${VARIANT:+_$VARIANT}
OUT=$BASE
CODE=/eagle/APS_IRI/vnikitin/marmoset_s4_alcf/code
TILES_FROM=""
STATS_AXIS=""
# tile name = without _sK_NNN.h5; combine_tile collects all its segments
tile_name() { printf 'mouse_brain2_hr_L%02d_r%d' $1 $2; }
DARK_FROM="--dark-from $RAW/mouse_brain2_hr_L01_r3_s1_001.h5"
FLAT_POOL="--flat-pool $RAW/mouse_brain2_hr_L*_r*_s1_[0-9][0-9][0-9].h5"
