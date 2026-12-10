# Mouse brain high-resolution mosaic: scanning protocol

Low-res reference: mouse_brain_L1..L4 (Vieworks, 1.88 um), brain from Y = -9.5 to about 4.75 mm, max radius 5.08 mm.

## Geometry (Orca, 0.456 um pixel, 4432 x 2368 px)
- Off-axis 360 deg scans, rotation axis at raw column 600 in ring 1 (axis at column 600 - (k-1)*3819 in ring k).
- Horizontal: ring step 3819 px (overlap 613 px = marmoset 511 px + 20 %); sample X = r1 0.753, r2 2.494, r3 4.236 mm.
  Sign and zero from sandstone_hr: axis column = 2251 - X/0.456e-3 (content moves left as X grows).
- Vertical: level step 2040 px = 0.930 mm (overlap 328 px = marmoset 273 px + 20 %); first level centred at Y = -9.5 mm.
  Y = -9.500, -8.570, -7.640, -6.709, -5.779, -4.849, -3.919, -2.988, -2.058, -1.128, -0.198, 0.733, 1.663, 2.593, 3.523, 4.454.
- Rings per level: ring k reaches radius r1 1.75, r2 3.49, r3 5.23 mm.
  Ring 3 only where tissue radius exceeds ring 2 (L4-L14); the other ring-3 positions are grid fillers.

## Angles
- Tiles with tissue: 20480 angles over 360 deg, step 0.01758 deg (400 encoder counts); 180 deg is exactly angle 10240.
- Grid fillers (no tissue): 2048 angles, step 0.1758 deg (4000 counts); 180 deg is angle 1024.
- Encoder 4.39453e-5 deg/count (8,192,000 per turn). The step actually used is (range)/NumAngles rounded to counts, not the config RotationStep.
  Set the scan range to 360 deg at the beamline (as for sandstone).

## Per scan
- Template: mouse_brain_hr_z600 config (Orca, exposure 0.1 s, 20 flats at the start of every scan, flats with sample out at X = 23 mm).
- Darks (10) only in the first scan.
- File names data/mouse_brain_hr_mosaic_L<level>_r<ring>_s1; configs in configs/.

## Order
Level by level, Y ascending; on every level the outer ring first, then inward (r3, r2, r1), to cause less radiation damage.

## Check on the first scan
h5 process/acquisition/rotation/step = 0.01758, exchange/theta[10240] = 180.000 (filler tile: theta[1024]); axis near column 600 (datasets/sandstone_hr/axis_check.py).

## Scan list (48 scans)
| # | level | ring | X (mm) | Y (mm) | angles | note |
|---|---|---|---|---|---|---|
| 1 | L1 | r3 | 4.236 | -9.500 | 2048 | no tissue, grid filler |
| 2 | L1 | r2 | 2.494 | -9.500 | 20480 |  |
| 3 | L1 | r1 | 0.753 | -9.500 | 20480 |  |
| 4 | L2 | r3 | 4.236 | -8.570 | 2048 | no tissue, grid filler |
| 5 | L2 | r2 | 2.494 | -8.570 | 20480 |  |
| 6 | L2 | r1 | 0.753 | -8.570 | 20480 |  |
| 7 | L3 | r3 | 4.236 | -7.640 | 2048 | no tissue, grid filler |
| 8 | L3 | r2 | 2.494 | -7.640 | 20480 |  |
| 9 | L3 | r1 | 0.753 | -7.640 | 20480 |  |
| 10 | L4 | r3 | 4.236 | -6.709 | 20480 |  |
| 11 | L4 | r2 | 2.494 | -6.709 | 20480 |  |
| 12 | L4 | r1 | 0.753 | -6.709 | 20480 |  |
| 13 | L5 | r3 | 4.236 | -5.779 | 20480 |  |
| 14 | L5 | r2 | 2.494 | -5.779 | 20480 |  |
| 15 | L5 | r1 | 0.753 | -5.779 | 20480 |  |
| 16 | L6 | r3 | 4.236 | -4.849 | 20480 |  |
| 17 | L6 | r2 | 2.494 | -4.849 | 20480 |  |
| 18 | L6 | r1 | 0.753 | -4.849 | 20480 |  |
| 19 | L7 | r3 | 4.236 | -3.919 | 20480 |  |
| 20 | L7 | r2 | 2.494 | -3.919 | 20480 |  |
| 21 | L7 | r1 | 0.753 | -3.919 | 20480 |  |
| 22 | L8 | r3 | 4.236 | -2.988 | 20480 |  |
| 23 | L8 | r2 | 2.494 | -2.988 | 20480 |  |
| 24 | L8 | r1 | 0.753 | -2.988 | 20480 |  |
| 25 | L9 | r3 | 4.236 | -2.058 | 20480 |  |
| 26 | L9 | r2 | 2.494 | -2.058 | 20480 |  |
| 27 | L9 | r1 | 0.753 | -2.058 | 20480 |  |
| 28 | L10 | r3 | 4.236 | -1.128 | 20480 |  |
| 29 | L10 | r2 | 2.494 | -1.128 | 20480 |  |
| 30 | L10 | r1 | 0.753 | -1.128 | 20480 |  |
| 31 | L11 | r3 | 4.236 | -0.198 | 20480 |  |
| 32 | L11 | r2 | 2.494 | -0.198 | 20480 |  |
| 33 | L11 | r1 | 0.753 | -0.198 | 20480 |  |
| 34 | L12 | r3 | 4.236 | 0.733 | 20480 |  |
| 35 | L12 | r2 | 2.494 | 0.733 | 20480 |  |
| 36 | L12 | r1 | 0.753 | 0.733 | 20480 |  |
| 37 | L13 | r3 | 4.236 | 1.663 | 20480 |  |
| 38 | L13 | r2 | 2.494 | 1.663 | 20480 |  |
| 39 | L13 | r1 | 0.753 | 1.663 | 20480 |  |
| 40 | L14 | r3 | 4.236 | 2.593 | 20480 |  |
| 41 | L14 | r2 | 2.494 | 2.593 | 20480 |  |
| 42 | L14 | r1 | 0.753 | 2.593 | 20480 |  |
| 43 | L15 | r3 | 4.236 | 3.523 | 2048 | no tissue, grid filler |
| 44 | L15 | r2 | 2.494 | 3.523 | 20480 |  |
| 45 | L15 | r1 | 0.753 | 3.523 | 20480 |  |
| 46 | L16 | r3 | 4.236 | 4.454 | 2048 | no tissue, grid filler |
| 47 | L16 | r2 | 2.494 | 4.454 | 20480 |  |
| 48 | L16 | r1 | 0.753 | 4.454 | 20480 |  |
