"""Figure to watch the high-res scan: tile status grid, beam signal per segment, progress / ETA.
   python monitor_scan.py PLAN.csv SCAN_DIR OUT.png      SCAN_DIR = folder with scan_log.csv, beam_check.csv (written by mosaic_scan_mouse2.py)
Green = accepted, orange = accepted after a repeat, red = last attempt failed, grey = not scanned yet; a tile is green when ALL its segments are."""
import sys, csv, os, datetime as dt, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plan, d, out = sys.argv[1:4]
rows = list(csv.DictReader(open(plan))); L = sorted({int(r["level"]) for r in rows}); R = sorted({int(r["ring"]) for r in rows})
seg = {}
for r in rows: seg.setdefault((int(r["level"]), int(r["ring"])), set()).add(int(r["segment"]))
log = list(csv.DictReader(open(os.path.join(d, "scan_log.csv")))) if os.path.exists(os.path.join(d, "scan_log.csv")) else []
st = {}   # (level, ring, seg) -> (ok, attempts)
for r in log:
    k = (int(r["level"]), int(r["ring"]), int(r["segment"])); a = int(r["attempt"]); ok = r["result"] == "OK"
    st[k] = (ok, max(a, st.get(k, (0, 0))[1]))
grid = np.zeros((len(L), len(R)))        # 0 todo, 1 ok, 2 ok after repeat, 3 failed
for i, l in enumerate(L):
    for j, r in enumerate(R):
        ss = [st.get((l, r, s)) for s in seg[(l, r)]]
        if all(x is None for x in ss): continue
        if any(x is None for x in ss): grid[i, j] = 0.5; continue
        grid[i, j] = 3 if any(not x[0] for x in ss) else 2 if any(x[1] > 1 for x in ss) else 1
fig, ax = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw=dict(width_ratios=[1, 1.6, 1.4]))
cm = matplotlib.colors.ListedColormap(["#cccccc", "#f2d16b", "#4caf50", "#f08c2c", "#d9534f"])
ax[0].imshow(np.digitize(grid, [0.1, 0.9, 1.9, 2.9]) , cmap=cm, vmin=0, vmax=4, aspect="auto", origin="lower")
ax[0].set_xticks(range(len(R))); ax[0].set_xticklabels(["r%d" % r for r in R]); ax[0].set_yticks(range(len(L))); ax[0].set_yticklabels(["L%d" % l for l in L], fontsize=7)
ax[0].set_title("tiles: grey todo / yellow partial / green ok / orange repeated / red failed", fontsize=8)
bc = os.path.join(d, "beam_check.csv")
if os.path.exists(bc):
    b = [r for r in csv.DictReader(open(bc)) if r["median"]]
    t = [dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S") for r in b]; m = [float(r["median"]) for r in b]
    bad = [int(r["bad_frames"] or 0) > 0 or r["ok"] != "True" for r in b]
    ax[1].plot(t, m, ".-", lw=0.6); ax[1].plot([x for x, y in zip(t, bad) if y], [x for x, y in zip(m, bad) if y], "rx", ms=8, label="bad")
    ax[1].set_title("median signal of every accepted/rejected segment file (beam monitor)"); ax[1].set_ylabel("counts"); ax[1].legend(); ax[1].tick_params(axis="x", rotation=30)
if log:
    t = [dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S") for r in log]; ok = np.cumsum([r["result"] == "OK" for r in log])
    ax[2].plot(t, ok, lw=1); n = len(rows); ax[2].axhline(n, color="k", ls=":")
    if len(t) > 3 and ok[-1] < n:
        rate = (ok[-1] - ok[0]) / max((t[-1] - t[0]).total_seconds(), 1); eta = t[-1] + dt.timedelta(seconds=(n - ok[-1]) / rate)
        ax[2].set_title("segments accepted %d / %d, ETA %s (avg pace)" % (ok[-1], n, eta.strftime("%H:%M")))
    else: ax[2].set_title("segments accepted %d / %d" % (ok[-1], n))
    ax[2].tick_params(axis="x", rotation=30)
plt.tight_layout(); plt.savefig(out, dpi=110); print("wrote", out)
