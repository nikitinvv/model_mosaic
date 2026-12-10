# Big sandstone full2, scans 104–121

18 off-axis 360° scans, 9 heights × 2 columns (18001 projections,
2748 × 8192 each). Same pipeline and settings as `../big_sandstone`.

```bash
cd ~/mosaic_modeling/datasets/big_sandstone2
bash run_pipeline_sandstone2.sh       # on tomo2, uses all 11 GPUs
```

Output in `/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched/model_big1x/`
(`stitched.h5`, `paganin.h5`, `rec.h5`).

## Status

- **Data:** all 18 scans are on /data2.
- **Tile positions:** measured with `measure_overlaps.sh`. The outer column is
  at 3176 px, and the rows are 2116.7–2117.5 px apart.
- **Axis:** 943 (tomocupy convention), measured with `../find_center_pairs.py`,
  1 px left of full's.
- **Not run yet.** It needs about 64 TB on /data2.
