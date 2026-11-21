# marmoset s4: several levels x rings -> one volume, stitched by angles.
# Sourced by run_levels.pbs.  Every step skips finished work: resubmit to continue.
#   1 tiles + band stats  2 gains + stitch + fold + paganin  3 fbp  4 figures

umask 002
module use /soft/modulefiles; module load conda/2025-09-25; conda activate base
export PYTHONPATH=$CODE:$CODE/../pylib HDF5_USE_FILE_LOCKING=FALSE MOSAIC_SKIP_MPI_FINALIZE=1
NN=$(wc -l < $PBS_NODEFILE)
MPI="mpiexec -n $((NN * 4)) --ppn 4 --depth=8 --cpu-bind depth $CODE/set_affinity_gpu_polaris.sh"
mkdir -p $OUT/tiles $OUT/logs $OUT/figures
lfs setstripe -c 32 -S 16M $OUT 2>/dev/null; lfs setstripe -c 32 -S 16M $OUT/tiles 2>/dev/null
cd $CODE
exec > >(tee -a $OUT/logs/job.out) 2>&1
set -e
LV=($LEVELS); NL=${#LV[@]}; STEP=$((H - VOVERLAP))
echo "levels $LEVELS, rings $RINGS, angle step $ANGLE_STEP, $NN nodes, $(date)"

failed() { if grep -q -a -E "Traceback|died from signal|Killed|Out of memory|OutOfMemory" $1; then echo "FAILED: see $1"; exit 1; fi; }
TILEF=""; for L in $LEVELS; do for r in $RINGS; do TILEF="$TILEF $OUT/tiles/L${L}_r$r.h5"; done; done

# 1. tiles, one group of TILE_RPR ranks per ring (0 = ranks / rings); stored frame by frame
RINGS_ARG=""; for r in $RINGS; do for L in $LEVELS; do
  [ -f $OUT/tiles/L${L}_r$r.h5 ] || RINGS_ARG="$RINGS_ARG --ring marmoset_s4_L${L}_r$r $OUT/tiles/L${L}_r$r.h5 $OUT/logs/tile_L${L}_r$r.log"
done; done
if [ -n "$RINGS_ARG" ]; then
  echo "tiles -> $OUT/logs/tile_L*_r*.log"
  $MPI python tiles_driver.py $RINGS_ARG --ranks-per-ring $TILE_RPR -- \
    --raw-dir $RAW \
    --dark-from $RAW/marmoset_s4_L4_r1_s1_0001.h5 --flat-pool $RAW/marmoset_s4_L*_r*_[0-9][0-9][0-9][0-9].h5 \
    --dtheta ${DTHETA:-0.0051416015625} --angle-step $ANGLE_STEP --fw-sigma 1 --fw-level ${FW_LEVEL:-8} --nz $TILE_NZ --nz-gpu 2 \
    --stats $OVERLAP $VOVERLAP $AXIS \
    2>&1 | grep --line-buffered -av "^RANK=\|GTL_DEBUG\|Profile environment\|^$" || true
fi
for f in $TILEF; do [ -f $f ] || { echo "tiles not finished ($f): resubmit"; exit 1; }; done
# 2. gains (from the band stats) + stitch + fold + paganin, by angles, in row bands -> paganin_sino.h5
TILES=""; for ((i = 0; i < NL; i++)); do for r in $RINGS; do
  TILES="$TILES $OUT/tiles/L${LV[i]}_r$r.h5:$((i * STEP)):$(( (r - 1) * (W - OVERLAP) ))"; done; done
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

# 3. fbp -> rec.h5 (+ x-z and y-z cuts through the middle)
if [ ! -f $OUT/rec.done ]; then
  FILL=""; [ -f $OUT/rec.h5 ] && FILL="--fill"
  echo "fbp $FILL -> $OUT/logs/fbp.log"
  $MPI python fbp.py --data-dir $OUT --filter shepp --col-hp 501 \
    --ortho-y $((N / 2)) --ortho-x $((N / 2)) $FILL > $OUT/logs/fbp.log 2>&1 || true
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
  --px $(python -c "print($PIXEL * 1e3)") > $OUT/logs/figure.log 2>&1
for Z in $ZS; do
  python zoom_figs.py $OUT/rec.h5 "L$LEVELS slice $Z" ${F}_xy_z$Z.png $Z --px $(python -c "print($PIXEL * 1e3)") \
    >> $OUT/logs/figure.log 2>&1 || echo "zoom figure z=$Z failed: see $OUT/logs/figure.log"
done
echo "done $(date)   figures: $OUT/figures"
