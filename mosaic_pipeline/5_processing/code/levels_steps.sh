# marmoset s4: several levels x rings -> one volume, stitched by angles.
# Sourced by the run scripts (datasets/*/run_*.pbs).  Every step skips finished work: resubmit to continue.
#   1 tiles + band stats  2 gains + stitch + fold + paganin  3 fbp  4 figures

umask 002
module use /soft/modulefiles; module load conda/2025-09-25; conda activate base
export PYTHONPATH=$CODE:$CODE/../pylib HDF5_USE_FILE_LOCKING=FALSE MOSAIC_SKIP_MPI_FINALIZE=1
HOSTS=$PBS_NODEFILE                  # minus EXCLUDE_NODES (bad nodes)
if [ -n "$EXCLUDE_NODES" ]; then
  HOSTS=/tmp/hosts.$PBS_JOBID
  grep -v -F "$(printf '%s\n' $EXCLUDE_NODES)" $PBS_NODEFILE > $HOSTS
fi
NN=$(wc -l < $HOSTS)
MPI="mpiexec --hostfile $HOSTS -n $((NN * 4)) --ppn 4 --depth=8 --cpu-bind depth $CODE/set_affinity_gpu_polaris.sh"
FBP_PPN=${FBP_PPN:-4}                # FBP ranks per node (fewer for a wide volume: host memory)
MPIF="mpiexec --hostfile $HOSTS -n $((NN * FBP_PPN)) --ppn $FBP_PPN --depth=$((32 / FBP_PPN)) --cpu-bind depth $CODE/set_affinity_gpu_polaris.sh"
mkdir -p $OUT/tiles $OUT/logs $OUT/figures
lfs setstripe -c 32 -S 16M $OUT 2>/dev/null; lfs setstripe -c 32 -S 16M $OUT/tiles 2>/dev/null
cd $CODE
exec > >(tee -a $OUT/logs/job.out) 2>&1
set -e
LV=($LEVELS); NL=${#LV[@]}; STEP=$((H - VOVERLAP))
echo "levels $LEVELS, rings $RINGS, angle step $ANGLE_STEP, $NN nodes, $(date)"

# tile (raw file name without _NNNN.h5) of level L, ring r; a run script may redefine it and set
# DARK_FROM / FLAT_POOL (full options; empty FLAT_POOL = each tile's own flats)
type tile_name >/dev/null 2>&1 || tile_name() { echo marmoset_s4_L$1_r$2; }
failed() { if grep -q -a -E "Traceback|died from signal|Killed|Out of memory|OutOfMemory" $1; then echo "FAILED: see $1"; exit 1; fi; }
# reuse tiles made with the same settings by earlier runs (TILES_FROM: one or more folders)
for L in $LEVELS; do for r in $RINGS; do for d in $TILES_FROM; do
  [ ! -e $OUT/tiles/L${L}_r$r.h5 ] && [ -f $d/L${L}_r$r.h5 ] && ln -s $d/L${L}_r$r.h5 $OUT/tiles/
done; done; done
TILEF=""; for L in $LEVELS; do for r in $RINGS; do TILEF="$TILEF $OUT/tiles/L${L}_r$r.h5"; done; done

# 1. tiles, TILE_RPR ranks per ring (0 = ranks / rings)
RINGS_ARG=""; for r in $RINGS; do for L in $LEVELS; do
  [ -f $OUT/tiles/L${L}_r$r.h5 ] || RINGS_ARG="$RINGS_ARG --ring $(tile_name $L $r) $OUT/tiles/L${L}_r$r.h5 $OUT/logs/tile_L${L}_r$r.log"
done; done
if [ -n "$RINGS_ARG" ]; then
  echo "tiles -> $OUT/logs/tile_L*_r*.log"
  $MPI python tiles_driver.py $RINGS_ARG --ranks-per-ring $TILE_RPR -- \
    --raw-dir $RAW \
    ${DARK_FROM---dark-from $RAW/marmoset_s4_L4_r1_s1_0001.h5} ${FLAT_POOL---flat-pool $RAW/marmoset_s4_L*_r*_[0-9][0-9][0-9][0-9].h5} \
    --dtheta ${DTHETA:-0.0051416015625} --angle-step $ANGLE_STEP --fw-sigma ${FW_SIGMA:-1} --fw-level ${FW_LEVEL:-8} --nz $TILE_NZ --nz-gpu 2 $TILE_EXTRA \
    --stats $OVERLAP $VOVERLAP ${STATS_AXIS:-$AXIS} \
    2>&1 | grep --line-buffered -av "^RANK=\|GTL_DEBUG\|Profile environment\|^$" || true
fi
for f in $TILEF; do [ -f $f ] || { echo "tiles not finished ($f): resubmit"; exit 1; }; done
[ -n "$TILES_ONLY" ] && { echo "tiles done $(date) (TILES_ONLY: stopping here)"; exit 0; }
# 1b. geometry check on the tiles (about 1 min, login-node style, one process): measures ring shift, level overlap and rotation axis and
# compares them with OVERLAP / VOVERLAP / AXIS; writes figures/geometry_check.png and WARN lines (GEOM_STRICT=1: stop on a warning)
if [ ! -f $OUT/geometry_check.json ]; then
  python check_geometry.py --tiles $OUT/tiles --levels $LEVELS --rings $RINGS --overlap $OVERLAP --voverlap $VOVERLAP --axis ${STATS_AXIS:-$AXIS} \
    --out-png $OUT/figures/geometry_check.png --out-json $OUT/geometry_check.json > $OUT/logs/geometry.log 2>&1 || true
  grep -a "^L[0-9]\|WARN\|geometry OK" $OUT/logs/geometry.log || true
  [ -n "$GEOM_STRICT" ] && grep -q -a WARN $OUT/logs/geometry.log && { echo "geometry check: warnings, stopping (GEOM_STRICT)"; exit 1; }
fi
# 2. gains (from the band stats) + stitch + fold + paganin, by angles, in row bands -> paganin_sino.h5
# ring r sits at column (r-1)*(W-OVERLAP); REVERSE_RINGS=1: ring 1 is the rightmost (the frames are flipped)
NR=$(echo $RINGS | wc -w)
TILES=""; for ((i = 0; i < NL; i++)); do for r in $RINGS; do
  IDX=$((r - 1)); [ -n "$REVERSE_RINGS" ] && IDX=$((NR - r))
  TILES="$TILES $OUT/tiles/L${LV[i]}_r$r.h5:$((i * STEP)):$((IDX * (W - OVERLAP)))"; done; done
if [ ! -f $OUT/paganin_sino.h5 ]; then
  echo "stitch_paganin.py -> $OUT/logs/stitch_paganin.log"
  $MPI python stitch_paganin.py --tiles $TILES --center $AXIS \
    --match-overlap 501 --match-level 501 --match-fold $MATCH_FOLD \
    --energy $ENERGY --voxelsize $PIXEL --distance $DISTANCE --alpha $ALPHA \
    --band-rows $BAND_ROWS --block $SP_BLOCK --out $OUT/paganin_sino.h5 > $OUT/logs/stitch_paganin.log 2>&1 || true
  failed $OUT/logs/stitch_paganin.log
  [ -f $OUT/paganin_sino.h5 ] || { echo "stitch_paganin not finished: resubmit"; exit 1; }
fi
N=$(python -c "import h5py; d=h5py.File('$OUT/paganin_sino.h5','r')['exchange/data']; print(d.attrs.get('width', d.shape[2]))")

# 3. fbp -> rec.h5 (+ x-z and y-z cuts 512 px off the middle)
if [ ! -f $OUT/rec.done ]; then
  FILL=""; [ -f $OUT/rec.h5 ] && FILL="--fill"
  echo "fbp $FILL -> $OUT/logs/fbp.log"
  $MPIF python fbp.py --data-dir $OUT --filter ${FBP_FILTER:-shepp} --col-hp 1001 \
    --ortho-y $((N / 2 + 512)) --ortho-x $((N / 2 + 512)) $FILL > $OUT/logs/fbp.log 2>&1 || true
  failed $OUT/logs/fbp.log
  grep -q -a "^wrote" $OUT/logs/fbp.log && touch $OUT/rec.done
fi
[ -f $OUT/rec.done ] || { echo "fbp not finished: resubmit"; exit 1; }

# 4. figures: ortho cuts with level seams; x-y slices mid-level and mid-overlap with zooms
F=$OUT/figures/s4_L$(echo $LEVELS | tr ' ' '-')
SEAMS=""; ZS=""
for ((i = 0; i < NL; i++)); do
  ZS="$ZS $((i * STEP + H / 2))"
  [ $i -gt 0 ] && { SEAMS="$SEAMS $((i * STEP)) $(( (i - 1) * STEP + H ))"; ZS="$ZS $(( i * STEP + VOVERLAP / 2 ))"; }
done
python ortho_figs.py $OUT/rec.h5 $F "s4 L$LEVELS axis $AXIS overlap $OVERLAP/$VOVERLAP" --seam $SEAMS \
  --cuts $((N / 2 + 512)) $((N / 2 + 512)) \
  --px $(python -c "print($PIXEL * 1e3)") ${VRANGE:+--vrange $VRANGE} > $OUT/logs/figure.log 2>&1
for Z in $ZS; do
  python zoom_figs.py $OUT/rec.h5 "L$LEVELS slice $Z" ${F}_xy_z$Z.png $Z --px $(python -c "print($PIXEL * 1e3)") ${VRANGE:+--vrange $VRANGE} \
    >> $OUT/logs/figure.log 2>&1 || echo "zoom figure z=$Z failed: see $OUT/logs/figure.log"
done
echo "done $(date)   figures: $OUT/figures"
