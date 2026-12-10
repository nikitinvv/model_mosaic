"""Scan plan for the rescan (mouse_brain2_hr): dense windows (brain in view) + sparse windows, from sparse16_windows.json.
   python make_rescan_plan.py WINDOWS.json scan_list.csv OUTDIR [--dense 20480]
Writes OUTDIR/plan_rescan.csv and SCAN_PROTOCOL_RESCAN.md."""
import argparse, csv, json, os
ap = argparse.ArgumentParser(); ap.add_argument("windows"); ap.add_argument("scan_list"); ap.add_argument("outdir")
ap.add_argument("--dense", type=int, default=20480); ap.add_argument("--sparse-every", type=int, default=10); ap.add_argument("--exposure", type=float, default=0.03)
a = ap.parse_args()
CPR = 8192000; STEP_D = CPR // a.dense; STEP_S = STEP_D * a.sparse_every; GRID = STEP_S          # sparse step = grid of every window edge
assert CPR % a.dense == 0 and CPR % STEP_S == 0 and (CPR // 2) % STEP_S == 0
win = json.load(open(a.windows))
pos = {}
for r in csv.DictReader(open(a.scan_list)): pos[(int(r["level"]), int(r["ring"]))] = (float(r["sample_x_mm"]), float(r["sample_y_mm"]))
def to_counts(d): return int(round(d / 360.0 * CPR))
rows = []; tile = 0; ntile = {}
for L in sorted({l for l, r in pos}):
    for R in (3, 2, 1):                                           # outer ring first
        tile += 1; ws = win["%d_%d" % (L, R)]
        iv = sorted((max(0, to_counts(s) // GRID * GRID), min(CPR, -(-to_counts(e) // GRID) * GRID)) for s, e in ws)   # edges rounded outward to the sparse grid
        merged = []
        for s, e in iv:
            if merged and s <= merged[-1][1]: merged[-1][1] = max(merged[-1][1], e)
            else: merged.append([s, e])
        MIN = int(10 / 360.0 * CPR) // GRID * GRID                    # sparse gaps shorter than 10 deg are recorded dense (no tiny segments)
        filled = []; cur = 0
        for s, e in merged:
            if s - cur < MIN and s > cur and (cur == 0 or filled): pass
            filled.append([s, e])
        merged = []
        for s, e in filled:
            if merged and (s - merged[-1][1] < MIN): merged[-1][1] = e
            else: merged.append([s, e])
        if merged and merged[0][0] < MIN: merged[0][0] = 0
        if merged and CPR - merged[-1][1] < MIN: merged[-1][1] = CPR
        segs = []; cur = 0
        for s, e in merged:
            if s > cur: segs.append(("sparse", cur, s))
            segs.append(("dense", s, e)); cur = e
        if cur < CPR: segs.append(("sparse", cur, CPR))
        if not merged: segs = [("filler", 0, CPR)]
        for k, (kind, s, e) in enumerate(segs, 1):
            st = STEP_D if kind == "dense" else STEP_S; n = (e - s) // st
            rows.append(dict(scan=tile, level=L, ring=R, sample_x_mm=pos[(L, R)][0], sample_y_mm=pos[(L, R)][1], segment=k, kind=kind,
                             start_deg=round(s * 360.0 / CPR, 5), n_angles=n, step_deg=round(st * 360.0 / CPR, 8), end_deg=round(e * 360.0 / CPR, 5),
                             start_count=s, step_count=st, end_count=e, note=""))
        # 180 deg must be a recorded angle
        assert any(r["scan"] == tile and r["start_count"] <= CPR // 2 < r["end_count"] and (CPR // 2 - r["start_count"]) % r["step_count"] == 0 for r in rows), (L, R)
os.makedirs(a.outdir, exist_ok=True)
cols = ["scan", "level", "ring", "sample_x_mm", "sample_y_mm", "segment", "kind", "start_deg", "n_angles", "step_deg", "end_deg", "start_count", "step_count", "end_count", "note"]
with open(os.path.join(a.outdir, "plan_rescan.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
tot = sum(r["n_angles"] for r in rows); nseg = len(rows); full = 48 * a.dense
print("tiles %d, segments %d, angles %d (all-dense %d, -%.1f%%)" % (tile, nseg, tot, full, 100 * (1 - tot / full)))
for ovh_seg in (15, 30, 60):
    secs = tot * a.exposure + 42 * tile + ovh_seg * (nseg - tile)
    print("  time at %.2f s exposure, 42 s per tile, %d s per extra segment: %.1f h" % (a.exposure, ovh_seg, secs / 3600))
