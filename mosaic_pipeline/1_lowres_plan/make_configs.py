#!/usr/bin/env python
"""Write one tomoscan config per planned high-res tile, in scan order (outer rings first).

    python make_configs.py plan.json template_hr.config configs/

Each scan: 360 deg, NUM angles (2048 for tiles without tissue, which only complete the grid) with step 360/NUM, so 180 deg is exactly angle NUM/2 (the step is a
a whole number of encoder counts (360 deg = 8192000 counts), so 180 deg is exactly on an angle).  Darks only in the first scan; every scan takes its own 20 flats.
Order: level by level (Y ascending), on each level outer ring first. Also writes plan_final.json, SCAN_PROTOCOL.md, scan_order.txt (order, file, X, Y).
"""
import csv, json, os, sys

plan, tmpl, out = sys.argv[1:4]
NUM = 20480
NUM_LOW = 2048                           # empty tiles (no tissue): 10x fewer angles, only to complete the grid
COUNTS = 8192000                         # rotation stage counts per 360 deg (4.39453e-5 deg per count, confirmed by the user)
for n in (NUM, NUM_LOW):                 # step must be a whole number of counts, so 180 deg is exactly on an angle
    assert COUNTS % n == 0 and n % 2 == 0
os.makedirs(out, exist_ok=True)
P = json.load(open(plan))
T = json.load(open(tmpl))
tiles = sorted(P["tiles"], key=lambda t: t["order"])
X = {t["ring"]: t["SampleInX"] for t in tiles}; Y = {t["level"]: t["SampleInY"] for t in tiles}
have = {(t["level"], t["ring"]) for t in tiles}
for r in sorted(X, reverse=True):                    # complete the grid, empty tiles last
    for l in sorted(Y):
        if (l, r) not in have:
            tiles.append(dict(level=l, ring=r, SampleInX=X[r], SampleInY=Y[l], order=len(tiles) + 1, low=True))
tiles.sort(key=lambda t: (t["level"], -t["ring"]))      # level by level, outer ring first on each level
for i, t in enumerate(tiles, 1):
    t["order"] = i
lines = []
for t in tiles:
    n = NUM_LOW if t.get("low") else NUM
    STEP = 360.0 / n
    c = dict(T)
    name = "mouse_brain_hr_mosaic_L%02d_r%d_s1" % (t["level"], t["ring"])
    c.update(RotationStart="0", RotationStep="%.11f" % STEP, NumAngles=str(n),
             SampleInX="%.3f" % t["SampleInX"], SampleInY="%.3f" % t["SampleInY"],
             FileName="data/" + name, SampleName="mouse_brain_hr_mosaic", DarkFieldMode="Start" if t["order"] == 1 else "None")
    c.pop("ScanUUID", None); c.pop("FullFileName", None)
    json.dump(c, open(os.path.join(out, name + ".config"), "w"), indent=2)
    lines.append("%2d  %s  X=%.3f  Y=%.3f  %d angles%s" % (t["order"], name, t["SampleInX"], t["SampleInY"], n, "  (empty tile)" if t.get("low") else ""))
open(os.path.join(out, "scan_order.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines)); print(len(lines), "configs;", NUM, "angles (%.5f deg) for tiles with tissue, %d (%.4f deg) for empty ones; 180 deg is angle %d / %d" % (360.0 / NUM, NUM_LOW, 360.0 / NUM_LOW, NUM // 2, NUM_LOW // 2))

# ---- final plan + protocol
for t in tiles:
    t["angles"] = NUM_LOW if t.get("low") else NUM
json.dump(dict(P, tiles=tiles), open("plan_final.json", "w"), indent=1)
rings = sorted(X); levels = sorted(Y)
tab = "\n".join("| %d | L%d | r%d | %.3f | %.3f | %d | %s |" % (t["order"], t["level"], t["ring"], t["SampleInX"], t["SampleInY"], t["angles"],
                 "no tissue, grid filler" if t.get("low") else "") for t in tiles)
open("SCAN_PROTOCOL.md", "w").write(f"""# Mouse brain high-resolution mosaic: scanning protocol

Low-res reference: mouse_brain_L1..L4 (Vieworks, 1.88 um), brain from Y = -9.5 to about 4.75 mm, max radius 5.08 mm.

## Geometry (Orca, 0.456 um pixel, 4432 x 2368 px)
- Off-axis 360 deg scans, rotation axis at raw column 600 in ring 1 (axis at column 600 - (k-1)*3819 in ring k).
- Horizontal: ring step 3819 px (overlap 613 px = marmoset 511 px + 20 %); sample X = {", ".join("r%s %.3f" % (r, X[r]) for r in rings)} mm.
  Sign and zero from sandstone_hr: axis column = 2251 - X/0.456e-3 (content moves left as X grows).
- Vertical: level step 2040 px = 0.930 mm (overlap 328 px = marmoset 273 px + 20 %); first level centred at Y = -9.5 mm.
  Y = {", ".join("%.3f" % Y[l] for l in levels)}.
- Rings per level: ring k reaches radius {", ".join("r%d %.2f" % (k + 1, (4431 - 600 + k * 3819) * 0.456e-3) for k in range(3))} mm.
  Ring 3 only where tissue radius exceeds ring 2 (L4-L14); the other ring-3 positions are grid fillers.

## Angles
- Tiles with tissue: {NUM} angles over 360 deg, step {360.0/NUM:.5f} deg ({COUNTS//NUM} encoder counts); 180 deg is exactly angle {NUM//2}.
- Grid fillers (no tissue): {NUM_LOW} angles, step {360.0/NUM_LOW:.4f} deg ({COUNTS//NUM_LOW} counts); 180 deg is angle {NUM_LOW//2}.
- Encoder 4.39453e-5 deg/count (8,192,000 per turn). The step actually used is (range)/NumAngles rounded to counts, not the config RotationStep.
  Set the scan range to 360 deg at the beamline (as for sandstone).

## Per scan
- Template: mouse_brain_hr_z600 config (Orca, exposure 0.1 s, 20 flats at the start of every scan, flats with sample out at X = 23 mm).
- Darks (10) only in the first scan.
- File names data/mouse_brain_hr_mosaic_L<level>_r<ring>_s1; configs in configs/.

## Order
Level by level, Y ascending; on every level the outer ring first, then inward (r3, r2, r1), to cause less radiation damage.

## Check on the first scan
h5 process/acquisition/rotation/step = {360.0/NUM:.5f}, exchange/theta[{NUM//2}] = 180.000 (filler tile: theta[{NUM_LOW//2}]); axis near column 600 (datasets/sandstone_hr/axis_check.py).

## Scan list ({len(tiles)} scans)
| # | level | ring | X (mm) | Y (mm) | angles | note |
|---|---|---|---|---|---|---|
{tab}
""")
print("wrote plan_final.json, SCAN_PROTOCOL.md")

# scan list for mosaic_scan_mouse.py
with open("scan_list.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["scan", "level", "ring", "sample_x_mm", "sample_y_mm", "n_angles", "step_count", "start_count", "note"])
    for t in tiles:
        w.writerow([t["order"], t["level"], t["ring"], "%.3f" % t["SampleInX"], "%.3f" % t["SampleInY"], t["angles"],
                    COUNTS // t["angles"], 0, "grid filler, no tissue" if t.get("low") else ""])
print("wrote scan_list.csv")
