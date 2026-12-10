# Mosaic tomography at 19-BM: from a low-res scan to a reconstruction (any sample larger than the field of view)

End-to-end recipe for any sample that does not fit in the detector field of view (brain, rock core, ...). The numbers and file names below are from our worked example: a whole mouse brain (`mouse_brain_hr_mosaic`, then a rescan at a longer distance `mouse_brain2_hr`).
Orca camera, ~0.46 um pixel, 4432 x 2368 frames, 70 keV. The sample is larger than the field of view, so it is scanned as a mosaic:
**rings** (sample X, off-axis 360-degree scans, 3 per level) x **levels** (sample Y, 16 of them). Example volume about 22800 x 22800 x 32700 voxels (~48-68 TB float32).

```
1 low-res scan -> 2 choose dense / sparse angles (optional: skip it for a plain dense scan) -> 3 high-res scan -> 4 measure geometry -> 5 tiles + stitch + Paganin + FBP (Polaris) -> 6 crop / bin
```

Folders: `monitor` (progress figures, see below), `1_lowres_plan`, `2_sparse_angles`, `3_scan`, `4_geometry`, `5_processing` (+ `code/`, a snapshot of the reconstruction code), `6_after`.
Paths in the scripts (`/eagle/APS_IRI/...`, `/gdata/...`, user names) are examples from our runs: change them to yours (grep for `vnikitin`, `mouse_`); the sample name is the `--base` option of the scan script and `tile_name()` in `settings.sh`.

## Watching it run: figures at every stage
| stage | what to look at |
|---|---|
| 1 plan | `plan.png` (levels x rings on the low-res silhouette) |
| 2 angles | `sparse.png`, `arcs_on_brain.py`, `strips_on_brain.py`, `schematic_angles.py`: dense (brain in view) vs sparse angles per tile |
| 3 scan | `python monitor/monitor_scan.py plan.csv SCAN_DIR scan.png` (run in the scan folder, any time): tile grid (green ok / orange repeated / red failed / yellow partial), median signal of every file (a dip = beam loss), segments accepted and ETA |
| 4 geometry | the PNG written by `find_overlap.py --out` (overlap match), `axis_ncc.py` curves, `stitch_v.py` (first projection stitched vertically: no visible seam = overlap right) |
| 5 tiles / recon | `python monitor/monitor_processing.py USER@polaris.alcf.anl.gov BASE proc.png` (tile grid, stitch units and FBP progress, queue); the recon job itself writes `rec_*/figures/` (orthogonal cuts with the level seams, x-y slices with zooms) - look at them as soon as the first levels are done |
| 6 after | slice movies (`6_after/slice_movie.py`), bin-16 views |
Examples of the two monitor figures: `monitor/mon_scan.png`, `monitor/mon_proc.png`.
Per-job text logs: `$BASE/logs/tile_L*_r*.log`, `stitch_paganin.log`, `fbp.log`, `job.out` (units done, read/write seconds per rank).

## Quick start: repeat the whole thing for a new sample (checklist)
1. **Scan low-res**, reconstruct, and set the mosaic from it (`1_lowres_plan/hr_plan.py`). Skip this if you already know the positions (write `scan_list.csv` by hand: scan, level, ring, sample_x_mm, sample_y_mm).
2. **Angles** (optional): `2_sparse_angles` -> `plan_rescan_<N>.csv`. For a plain dense scan write the plan with one dense segment per tile (`--dense N`, no windows).
3. **Beamline**: follow `3_scan/HOWTO_SCAN.md`: TomoScan checklist, `--dry-run`, then the real run; set the sample name with `--base`.
4. **While scanning**: copy the files to the compute site, run `monitor/monitor_scan.py`; measure overlaps/axis on the first levels (`4_geometry`) and put them in `settings.sh`.
5. **Polaris**: edit `5_processing/settings.sh` (sample name, paths, levels/rings, AXIS, OVERLAP, VOVERLAP, PIXEL, DISTANCE, ENERGY, ALPHA, DTHETA), copy it with `ready_levels.sh`, `run_*.pbs`, `auto_*.sh`, `plan.csv` to a jobs folder and the files in `code/` to `CODE`. Start `auto_tiles.sh` (tiles as data arrive), then `auto_rec.sh` (geometry check + stitch + Paganin + FBP + figures, resubmitted every hour until `rec.done`). Watch with `monitor/monitor_processing.py`.
6. **After**: bin / mask / crop (`6_after`).

## What is tested and what is not
| stage | status |
|---|---|
| 3 scan script, beam/frame check | used for the full 91-segment rescan (1.2 M angles), incl. repeats |
| 4 geometry tools, geometry check | used on the rescan; check reproduces the manual numbers |
| 5 tiles (sparse + dense, interpolation) | all 48 tiles of the rescan; automatic submission worked |
| 5 stitch + Paganin | full run on the rescan (48 TB), FBP running at the time of writing |
| 1 low-res plan (`hr_plan.py`), 2 sparse windows | used once for the first brain scan; needs a low-res reconstruction in the layout described in `hr_plan.py`; not generalised to other samples |
| 6 crop to the brain box | NOT written yet (bin + mask exist) |
| sample-specific numbers | in `settings.sh`, the plans and the README examples: replace for your sample |
| beamline specifics | 19-BM TomoScan PV names and the beam-permit PV are hard-coded in `3_scan/mosaic_scan.py` |

## 1. Low-res scan and the mosaic positions (`1_lowres_plan`)
1. Scan the whole sample at low resolution (we used 4 vertical positions, Vieworks 1.88 um, 180 deg, same optical centre as the Orca).
2. Reconstruct it. `hr_plan.py` finds the rotation axis, the sign of the image motion, the brain silhouette, and from that the levels (Y) and rings (X) needed:
   `python hr_plan.py --out OUTDIR` -> `plan.csv`, `plan.json`, `plan.png`. Check `plan.png`.
3. `make_configs.py` + `template_hr.config` make the per-tile TomoScan configs; `scan_list.csv` is the resulting position table
   (level, ring, sample_x_mm, sample_y_mm). Our values: X = 0.753 / 2.494 / 4.236 mm, Y = -9.5 ... 4.454 mm in 0.930 mm steps.

## 2. Choose dense and sparse angles (`2_sparse_angles`)
A ring only needs dense angles where the brain is inside its detector strip; elsewhere (resin, air) a sparse sampling (1 in 10) is enough, and the missing
angles are filled by linear interpolation when the tile is built.
1. `python make_slices.py REC.h5 SLICES.npz --levels 1 16 --step 2017 --height 2368` - bin-16 slice through the middle of every level
   (from any earlier reconstruction of the brain; for a low-res one use its own step/height and `--bin 1`, and mind the pixel size in step 2).
2. `python sparse_angles.py SLICES.npz sparse.png --thr 3e-5` - for every level/ring the angles at which the ring strip sees tissue
   (threshold on the bright tissue, not the resin; 150 px margin). Writes `sparse_windows.json`; check `sparse.png`.
   Windows shorter than 10 deg are merged. `arcs_on_brain.py`, `strips_on_brain.py`, `schematic_angles.py` draw checks on the brain.
3. `python make_rescan_plan.py sparse_windows.json scan_list.csv OUTDIR --dense 32000` -> `plan_rescan.csv` + protocol.
   Dense step = 8,192,000 counts / N (the encoder has 8,192,000 counts per turn, steps are whole counts); sparse = 10 x dense; segment edges on the sparse grid,
   so 180 deg is always hit. Per tile at most 5 segments; filler tiles (no tissue at all) are one sparse segment.
   `--dense` must divide 8,192,000 (20480, 25600, 32000 all do). Our rescan: `plan_rescan_32000.csv`, 91 segments, 1.2 M angles, ~11 h at 0.03 s.

## 3. High-res scan (`3_scan`, on the beamline computer)
**Full step-by-step instructions: `3_scan/HOWTO_SCAN.md`** (TomoScan GUI checklist, what the script sets, dry run, resume, monitoring). Short version:
`mosaic_scan.py PLAN.csv` drives TomoScan (PVs `19bm:TomoScan:*`) segment by segment: outer ring first, flats only at segment 1 of a tile,
darks only in the first plan row, `ReturnRotation` only after the tile's last segment, one file per segment
(`data/<name>_L<LL>_r<r>_s<seg>_<id>.h5`). After EVERY segment `check_beam.py` looks for beam loss **and** compares the frame count with the plan;
a bad segment is scanned again (up to 3 times).
```
python mosaic_scan.py plan_rescan_32000.csv --dry-run 1 6          # print the caputs, move nothing
python mosaic_scan.py plan_rescan_32000.csv                        # whole plan  (--exposure 0.03 default)
python mosaic_scan.py plan_rescan_32000.csv --at 5 2 3             # resume at level 5, ring 2, segment 3
python mosaic_scan.py plan_rescan_32000.csv --at 2 3 1 --only      # redo one segment
```
If the computer cannot read the data folder: `--check-cmd "ssh HOST /path/to/python /path/to/check_beam.py"`.
Logs: `scan_log.csv`, `beam_check.csv`, `good_files.txt`, `progress.json`. A repeated segment overwrites `_001` or becomes `_002`; the processing uses the newest file.
Set the detector distance **before** the run. Use ONE plan for the whole scan. See `SCAN_PROTOCOL_RESCAN.md` for the tile table.

## 4. Measure the geometry (`4_geometry`, on a machine that can read the raw data)
Use a few dense tiles (they have all 32,000 frames). Needed: ring overlap, level overlap, rotation axis.
- Ring shift (overlap = 4432 - shift): `python find_overlap.py TILE_r1.h5 TILE_r2.h5 --bin 4 --frames 0 8000 16000 24000 --search 0 944 10 30`
- Level shift (overlap = 2368 - shift): `python find_overlap.py L_a_r1.h5 L_b_r1.h5 --bin 4 --frames ... --search 504 0 20 10`
- Rotation axis (raw column, ring 1): `python axis_ncc.py TILE_r1.h5 --range 150 1500` (angle pairs theta / theta+180). Average over all levels; it may drift by a few px.
- `stitch_v.py` stitches the first projection of several levels vertically to check by eye.
Rescan values: ring shift 3795.6 px (overlap 636), level shift 2026.5 px (overlap 342), axis 612.25 (-> 612), pixel 0.459 um (ring step 1.742 mm / shift).
Pixel size = sample X step / ring shift in px; it must agree with Y step / level shift.

## 5. Processing on Polaris (`5_processing`)
Needs an ALCF allocation, the code in `code/` copied to one folder (`CODE` in `settings.sh`), and the raw data on /eagle.
Edit `settings.sh` first: names (`tile_name`), `RAW`, `JOBS`, `BASE`, levels/rings, `AXIS` (integer), `OVERLAP`, `VOVERLAP`, `PIXEL`, `DTHETA` (= 360 / dense angles),
`ENERGY`, `DISTANCE` (sample-detector, m: NOT the detector z), `ALPHA` (Paganin; larger = weaker smoothing, ~2e-3 for us), `FW_SIGMA` (ring removal), `DARK_FROM`, `FLAT_POOL`.
Copy `settings.sh`, `ready_levels.sh`, `run_*.pbs`, `plan.csv` to `$JOBS` (and keep the paths inside them consistent).
1. **Tiles** (while the scan is still running; each raw tile -> one clean projection stack on a uniform angle grid; sparse segments are linearly interpolated; flats pooled and blended in time):
   `qsub -l select=N run_tiles.pbs` (10 nodes per level, demand queue max 56 nodes, 1 h). `ready_levels.sh` lists the levels whose files are complete and whose next scan has started.
   `qsub -v FORCE_LEVELS=16 ...` builds exactly the given level. `auto_tiles.sh` resubmits every 5 min as data arrive.
2. **Geometry check, then stitch + fold + Paganin -> FBP -> figures**: `qsub run_rec.pbs` (52 nodes in our run; `-v RUN_LEVELS=1-5` for a subset). Each job is 1 h, every step skips finished work,
   so resubmit until `rec.done` exists (`auto_rec.sh` does this). Output: `rec_L1_L16/paganin_sino.h5` (~48 TB), `rec.h5`, `figures/`. Our rate: ~290 stitch units/min, ~14 GB/s writing.
   Before stitching, `run_rec.pbs` runs `code/check_geometry.py` once (~1 min): it measures the ring shift, level overlap and rotation axis from the tiles (3 levels: lowest, middle, highest) and compares them with `OVERLAP`, `VOVERLAP`, `AXIS`. Results: `$OUT/figures/geometry_check.png`, `$OUT/geometry_check.json`, `WARN` lines in `logs/job.out` (`GEOM_STRICT=1` stops the job on a warning; warnings only appear when the correlation is clear and the difference is > 3 px). Look at it before the long stitch runs. On our brain it reproduced the manual measurements (axis 608 at L1 and 613-614 at L9/L16, ring shift 3795.4, level overlap 342).
   Test on 3 levels first (`RUN_LEVELS=1-3`) to check axis, overlaps and alpha before the whole brain.

## 6. After the reconstruction (`6_after`)
`bin_rec.py` (bin 4/16 of rec.h5, many ranks; needs `5_processing/code/gio_h5.py` and `mpi_utils.py` on PYTHONPATH), `mask_bin4.py` (brain mask), `slice_movie.py` (mp4 slice movies). Planned: crop the volume to the brain bounding box (+100 px margin in x, y, z) from the bin-16 mask - not written yet.

## Lessons (things that bit us)
- The beam-loss check must also compare frame count and last angle with the plan: one scan ended after 39% of its angles and was logged OK.
- A repeated segment must not be mixed with the aborted file: use only the newest file of each segment, also in the flat pool.
- The stats step wants an integer axis. Raw data reach Polaris ~700 MB/s behind the scan (a tile every ~16 min): tile with a one-scan delay (flats of the next tile are blended in).
- Rotation encoder: 8,192,000 counts/rev, step = whole counts; choose the angle count so that 180 deg is on the grid.
- Never `pkill -f name` from a command line that contains `name`.
