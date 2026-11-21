# Mouse brain, scans 187–190

Four vertical 180° scans (6401 projections, 2748 × 5120 each) with the
rotation axis inside the frame, stitched vertically and reconstructed into
one volume. There is no 360° → 180° fold.

```bash
cd ~/mosaic_modeling/datasets/mouse
bash run_pipeline_187_190.sh          # on tomo2, uses all 11 GPUs
```

Output in `/data2/19BM/2026-11-Boyer-1026094_rec/Mouse_1612mm_vertical_full_187_190_stitched/model_big1x/`:

| file | step | size |
|---|---|---|
| `stitched.h5` | 1: dark/flat, dezinger, rings, stitch | 6401 × 8448 × 5120, 1.1 TB |
| `paganin.h5` | 2: Paganin | same, 1.1 TB |
| `rec.h5` | 3: FBP | 8421 × 5120 × 5120, 0.9 TB |

## Settings

At the top of `run_pipeline_187_190.sh`:

- axis 2548.5 (tomocupy convention)
- 1891 rows between scans, so 857 rows of overlap. Measured with
  `../find_overlap.py --bin 4 --search 513 0 120 20`: 187→188 gave 1890.8
  and 188→189 gave 1890.9, with horizontal shift ≈ 0.
- 70 keV, 1.9 µm pixel, 1.62 m distance (same setup as the marmoset)
- Paganin α = 8e-5, ramp filter

## What each step does

1. **Stitch** (`../stitch_fold.py --no-fold --flats both`), per scan:
   - dezinger 5
   - flat field interpolated per projection, from the 20 flats taken
     before the scan to the 20 taken after it, both stored in the scan's
     own file
   - fw ring removal

   Then it stitches the scans with a smooth 9th-order blend across the
   overlaps. All 6401 angles (0–180°) are kept.
2. **Paganin** (`../step7_paganin_large.py`), with tomocupy's edge padding.
3. **FBP** (`../step8_fbp_fold.py`), with tomocupy's Fourier method. It reads the
   axis from `stitched.h5` (`axis_column` = 2548.5).
