# Shoffstall OsO4 nerve, vertical mosaic, scans 056–060

Five off-axis 360° scans from 2-BM (2026-11), stacked vertically: 7415 projections,
4852 × 6464 pixels, 0.6994 µm, 30 keV, 300 mm. The stage y steps by 3.1 mm
(−9.0 → 3.4 mm). Scan 056 is the top of the sample and 060 the bottom.

```bash
cd ~/mosaic_modeling/datasets/shoffstall_OsO4
bash run_pipeline.sh          # steps 0-3 on tomo5, tomo4, tomo2 (11 GPUs)
```

## Data fixes before the pipeline

The raw files are read-only. `../../tomocupy_flat/destriping/fix_re_files.py`
writes corrected copies next to them, named `*_re_NNN_fixed.h5`:

- **Stale angles.** Frames whose recorded angle came from a frame about 97
  positions earlier, 1–2 per scan in 057–060, are moved to their slot on the
  regular angle grid.
- **Missing frames.** The 2–8 missing frames per scan are filled by linear
  interpolation from the neighbouring frames. Every scan now has 7415.
- **End flats.** Only the start flats were saved. The next scan's 20 flats are
  appended as end flats, giving 40 per scan. 060 is last, so it keeps its own
  20.

## Pipeline

| step | script | what |
|---|---|---|
| 0 | `../fix2bm_prepass.py` | 2-BM flat fix, per scan and projection: eigenflat weights and stripe profiles along the tilted stripe lines. It needs whole frames, so it runs as a separate pass. Output: `$OUT/fix2bm/fix2bm_NNN.h5` |
| 1 | `../stitch_fold.py` | dezinger; dynamic flat field + tilted destripe (`--fix2bm`); fw ring removal; axis tilt and shift (`--axis-slope`, `--tile-dx`); vertical stitch; fold 360° → 180° |
| 2 | `../step7_paganin_large.py` | Paganin, α = 1e-3 (same α meaning as tomocupy's `paganin`) |
| 3 | `../step8_fbp_fold.py` | FBP, shepp filter |

## Rotation axis

`find_axes.sh` runs tomocupy `try` reconstructions at 10% and 90% height of each
scan and fits a single tilted axis line through them:

- Within a scan the axis moves about 4.8 px over 3882 rows. Between scans it
  moves about 6 px per 3.1 mm step.
- Both fit the same slope, about 0.0013 columns per row (0.07°). So the axis is
  one tilted line across the whole mosaic.
- Step 1 rotates each tile so the axis is vertical, then shifts it so its axis
  lands on `CENTER`. This is equivalent to rotating the whole mosaic.

## Status

- **Vertical step:** 4432 rows, the nominal 3.1 mm / 0.6994 µm. `find_overlap.py`
  found no reliable match in the roughly 420-row overlap, so check the joins in a
  test slab.
