# Mouse brain, high-resolution mosaic rescan (longer propagation distance), sample `mouse_brain2_hr`

Same positions as the first scan (`mouse_brain_hr_mosaic`): X = 0.753 / 2.494 / 4.236 mm (rings 1/2/3), Y = -9.500 ... 4.454 mm in 0.930 mm steps (16 levels). Detector distance: set it before the run (not part of this plan).

- 48 tiles, **91 segments**, **766671 angles**, about **7.1 h** at 0.03 s exposure (42 s per tile + 15 s per extra segment; 7.6 h with 60 s per extra segment).
- Every segment is its own fly scan and its own file: `data/mouse_brain2_hr_L<level>_r<ring>_s<segment>_<id>.h5` (`<id>` = HDF plugin file number; a repeated segment gets the next id).
- Order: levels with increasing Y; on every level the OUTER ring first (r3, r2, r1); segments in angle order 0 -> 360 deg.
- **Dense** segment: step 400 counts = 0.017578 deg (brain is in view of the ring's detector strip). **Sparse** segment: step 4000 counts = 0.17578 deg (1 in 10 of the dense angles). **Filler** tile (no brain in view at any angle): one sparse segment, 2048 angles.
- All segment edges lie on the 4000-count grid, so every sparse angle is also a dense-grid angle and 180 deg is always hit (checked for every tile).
- Windows shorter than 10 deg are merged: short sparse gaps are recorded dense.
- `ReturnRotation` (TomoScan) is **No** for every segment except the **last segment of each tile (Yes)**, so the stage does not return to the start between segments (the next segment starts where the previous one ended); the original value is restored at exit.
- Flats only at segment 1 of every tile; darks only at the very first segment of the plan. Beam-loss check (check_beam.py) after EVERY segment file; a lost segment is scanned again (new file id).
- Dense windows come from the 0.46 um reconstruction of the first scan (levels 1-16, brain only, 150 px margin); angle sign and zero were checked on raw data of L06 r3: no flip or shift needed.

## How to run (beamline computer, in this folder)
```
python mosaic_scan_mouse2.py plan_rescan.csv --dry-run 1 6     # print the caputs of the first tiles, move nothing
python mosaic_scan_mouse2.py plan_rescan.csv                  # the whole plan
python mosaic_scan_mouse2.py plan_rescan.csv --at 5 2         # resume at level 5 ring 2 (segment 1)
python mosaic_scan_mouse2.py plan_rescan.csv --at 5 2 3       # resume at level 5 ring 2 segment 3
```
If this computer cannot read the data folder, run the check elsewhere:
`--check-cmd "ssh tomo4 /home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python /home/beams2/VNIKITIN/mosaic_modeling/datasets/mouse/hr_plan/check_beam.py"`.

## Plans with more angles (same windows, same order, same names)

`plan_rescan.csv` = `plan_rescan_20480.csv`: dense step 400 counts (20,480 per 360 deg).  More angles, choose by file name:

| plan file | dense angles / 360 deg | dense step | sparse step | total angles | time at 0.03 s (15 s / 60 s per extra segment) |
|---|---|---|---|---|---|
| plan_rescan_20480.csv (= plan_rescan.csv) | 20,480 | 400 counts | 4000 | 766,671 | 7.1 h / 7.7 h |
| plan_rescan_25600.csv | 25,600 | 320 counts | 3200 | 958,269 | 8.7 h / 9.3 h |
| plan_rescan_32000.csv | 32,000 | 256 counts | 2560 | 1,197,816 | 10.7 h / 11.3 h |

e.g. `python mosaic_scan_mouse2.py plan_rescan_32000.csv --dry-run 1 6`.  180 deg is hit exactly and the sparse angles are a subset
of the dense grid in all three plans.  Use ONE plan for the whole scan.  The tile table below is for the 20,480 plan (the windows are the same in the others).

## Tiles

| tile | level | ring | X, mm | Y, mm | segments (kind: from deg - to deg, n angles) |
|---|---|---|---|---|---|
| 1 | 1 | 3 | 4.236 | -9.5 | s1 filler 0.0-360.0 (2048) |
| 2 | 1 | 2 | 2.494 | -9.5 | s1 sparse 0.0-169.1 (962); s2 dense 169.1-212.9 (2490); s3 sparse 212.9-360.0 (837) |
| 3 | 1 | 1 | 0.753 | -9.5 | s1 dense 0.0-360.0 (20480) |
| 4 | 2 | 3 | 4.236 | -8.57 | s1 filler 0.0-360.0 (2048) |
| 5 | 2 | 2 | 2.494 | -8.57 | s1 dense 0.0-64.3 (3660); s2 sparse 64.3-130.1 (374); s3 dense 130.1-360.0 (13080) |
| 6 | 2 | 1 | 0.753 | -8.57 | s1 dense 0.0-360.0 (20480) |
| 7 | 3 | 3 | 4.236 | -7.64 | s1 filler 0.0-360.0 (2048) |
| 8 | 3 | 2 | 2.494 | -7.64 | s1 dense 0.0-360.0 (20480) |
| 9 | 3 | 1 | 0.753 | -7.64 | s1 dense 0.0-360.0 (20480) |
| 10 | 4 | 3 | 4.236 | -6.709 | s1 filler 0.0-360.0 (2048) |
| 11 | 4 | 2 | 2.494 | -6.709 | s1 dense 0.0-360.0 (20480) |
| 12 | 4 | 1 | 0.753 | -6.709 | s1 dense 0.0-360.0 (20480) |
| 13 | 5 | 3 | 4.236 | -5.779 | s1 dense 0.0-65.9 (3750); s2 sparse 65.9-147.5 (464); s3 dense 147.5-222.0 (4240); s4 sparse 222.0-313.4 (520); s5 dense 313.4-360.0 (2650) |
| 14 | 5 | 2 | 2.494 | -5.779 | s1 dense 0.0-360.0 (20480) |
| 15 | 5 | 1 | 0.753 | -5.779 | s1 dense 0.0-360.0 (20480) |
| 16 | 6 | 3 | 4.236 | -4.849 | s1 dense 0.0-84.4 (4800); s2 sparse 84.4-105.1 (118); s3 dense 105.1-232.4 (7240); s4 sparse 232.4-300.9 (390); s5 dense 300.9-360.0 (3360) |
| 17 | 6 | 2 | 2.494 | -4.849 | s1 dense 0.0-360.0 (20480) |
| 18 | 6 | 1 | 0.753 | -4.849 | s1 dense 0.0-360.0 (20480) |
| 19 | 7 | 3 | 4.236 | -3.919 | s1 dense 0.0-86.1 (4900); s2 sparse 86.1-100.4 (81); s3 dense 100.4-236.2 (7730); s4 sparse 236.2-296.4 (342); s5 dense 296.4-360.0 (3620) |
| 20 | 7 | 2 | 2.494 | -3.919 | s1 dense 0.0-360.0 (20480) |
| 21 | 7 | 1 | 0.753 | -3.919 | s1 dense 0.0-360.0 (20480) |
| 22 | 8 | 3 | 4.236 | -2.988 | s1 dense 0.0-85.8 (4880); s2 sparse 85.8-99.7 (79); s3 dense 99.7-239.1 (7930); s4 sparse 239.1-287.4 (275); s5 dense 287.4-360.0 (4130) |
| 23 | 8 | 2 | 2.494 | -2.988 | s1 dense 0.0-360.0 (20480) |
| 24 | 8 | 1 | 0.753 | -2.988 | s1 dense 0.0-360.0 (20480) |
| 25 | 9 | 3 | 4.236 | -2.058 | s1 dense 0.0-81.4 (4630); s2 sparse 81.4-103.7 (127); s3 dense 103.7-247.1 (8160); s4 sparse 247.1-282.0 (198); s5 dense 282.0-360.0 (4440) |
| 26 | 9 | 2 | 2.494 | -2.058 | s1 dense 0.0-360.0 (20480) |
| 27 | 9 | 1 | 0.753 | -2.058 | s1 dense 0.0-360.0 (20480) |
| 28 | 10 | 3 | 4.236 | -1.128 | s1 dense 0.0-68.6 (3900); s2 sparse 68.6-115.8 (269); s3 dense 115.8-249.8 (7620); s4 sparse 249.8-280.7 (176); s5 dense 280.7-360.0 (4510) |
| 29 | 10 | 2 | 2.494 | -1.128 | s1 dense 0.0-360.0 (20480) |
| 30 | 10 | 1 | 0.753 | -1.128 | s1 dense 0.0-360.0 (20480) |
| 31 | 11 | 3 | 4.236 | -0.198 | s1 dense 0.0-64.5 (3670); s2 sparse 64.5-126.7 (354); s3 dense 126.7-244.9 (6720); s4 sparse 244.9-290.9 (262); s5 dense 290.9-360.0 (3930) |
| 32 | 11 | 2 | 2.494 | -0.198 | s1 dense 0.0-360.0 (20480) |
| 33 | 11 | 1 | 0.753 | -0.198 | s1 dense 0.0-360.0 (20480) |
| 34 | 12 | 3 | 4.236 | 0.733 | s1 dense 0.0-58.0 (3300); s2 sparse 58.0-141.2 (473); s3 dense 141.2-254.9 (6470); s4 sparse 254.9-286.9 (182); s5 dense 286.9-360.0 (4160) |
| 35 | 12 | 2 | 2.494 | 0.733 | s1 dense 0.0-360.0 (20480) |
| 36 | 12 | 1 | 0.753 | 0.733 | s1 dense 0.0-360.0 (20480) |
| 37 | 13 | 3 | 4.236 | 1.663 | s1 dense 0.0-25.7 (1460); s2 sparse 25.7-169.5 (818); s3 dense 169.5-230.1 (3450); s4 sparse 230.1-297.9 (386); s5 dense 297.9-360.0 (3530) |
| 38 | 13 | 2 | 2.494 | 1.663 | s1 dense 0.0-360.0 (20480) |
| 39 | 13 | 1 | 0.753 | 1.663 | s1 dense 0.0-360.0 (20480) |
| 40 | 14 | 3 | 4.236 | 2.593 | s1 filler 0.0-360.0 (2048) |
| 41 | 14 | 2 | 2.494 | 2.593 | s1 dense 0.0-360.0 (20480) |
| 42 | 14 | 1 | 0.753 | 2.593 | s1 dense 0.0-360.0 (20480) |
| 43 | 15 | 3 | 4.236 | 3.523 | s1 filler 0.0-360.0 (2048) |
| 44 | 15 | 2 | 2.494 | 3.523 | s1 dense 0.0-189.3 (10770); s2 sparse 189.3-338.2 (847); s3 dense 338.2-360.0 (1240) |
| 45 | 15 | 1 | 0.753 | 3.523 | s1 dense 0.0-360.0 (20480) |
| 46 | 16 | 3 | 4.236 | 4.454 | s1 filler 0.0-360.0 (2048) |
| 47 | 16 | 2 | 2.494 | 4.454 | s1 dense 0.0-154.2 (8770); s2 sparse 154.2-360.0 (1171) |
| 48 | 16 | 1 | 0.753 | 4.454 | s1 dense 0.0-360.0 (20480) |
