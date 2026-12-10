"""Figure to watch the processing on Polaris: which tiles exist, stitch + Paganin progress, FBP progress, job queue.
   python monitor_processing.py USER@HOST BASE OUT.png [--rec rec_L1_L16] [--levels 16] [--units 16000]
Runs a few `ls`/`qstat` through ssh (no heavy work on the login node).  BASE = folder with tiles/ and rec_*/ (settings.sh: BASE)."""
import sys, subprocess, argparse, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = argparse.ArgumentParser(); p.add_argument("host"); p.add_argument("base"); p.add_argument("out")
p.add_argument("--rec", default="rec_L1_L16"); p.add_argument("--levels", type=int, default=16); p.add_argument("--units", type=int, default=16000)
a = p.parse_args()
cmd = ("cd %s; echo TILES; ls tiles 2>/dev/null | grep 'h5$'; echo STITCH; ls %s/paganin_sino.h5.part.done 2>/dev/null | wc -l; ls %s/paganin_sino.h5 2>/dev/null; "
       "echo FBP; ls %s/rec.h5.done 2>/dev/null | wc -l; ls %s/rec.done 2>/dev/null; echo QSTAT; qstat -u $USER 2>/dev/null | tail -n +6") % ((a.base,) + (a.rec,) * 4)
txt = subprocess.run(["ssh", a.host, cmd], capture_output=True, text=True).stdout.split("\n")
sec = {}; cur = None
for l in txt:
    if l in ("TILES", "STITCH", "FBP", "QSTAT"): cur = l; sec[cur] = []
    elif cur and l.strip(): sec[cur].append(l.strip())
grid = np.zeros((a.levels, 3))
for f in sec.get("TILES", []):
    L, r = f[1:-3].split("_r"); grid[int(L) - 1, int(r) - 1] = 1
stitch = int(sec["STITCH"][0]) if sec.get("STITCH") else 0; stitch_done = any(x.endswith("paganin_sino.h5") for x in sec.get("STITCH", [])[1:])
fbp = int(sec["FBP"][0]) if sec.get("FBP") else 0; done = any(x.endswith("rec.done") for x in sec.get("FBP", [])[1:])
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), gridspec_kw=dict(width_ratios=[0.8, 1.3, 1.6]))
ax[0].imshow(grid, cmap="Greens", vmin=0, vmax=1.3, aspect="auto", origin="lower"); ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["r1", "r2", "r3"])
ax[0].set_yticks(range(a.levels)); ax[0].set_yticklabels(["L%d" % (i + 1) for i in range(a.levels)], fontsize=7); ax[0].set_title("tiles built: %d / %d" % (grid.sum(), grid.size))
ax[1].barh(["stitch + Paganin\n(units)", "FBP\n(markers)"], [100 * (1 if stitch_done else stitch / a.units), 100 if done else 0], color=["#4c78a8", "#59a14f"])
ax[1].set_xlim(0, 100); ax[1].set_xlabel("%"); ax[1].set_title("reconstruction: stitch %s %d/%d, FBP %s" % ("done" if stitch_done else "running", stitch, a.units, "done" if done else "markers %d" % fbp), fontsize=9)
ax[2].axis("off"); ax[2].text(0, 1, "queue\n" + "\n".join(sec.get("QSTAT", ["(none)"])[:12]), family="monospace", fontsize=7, va="top")
plt.tight_layout(); plt.savefig(a.out, dpi=110); print("wrote", a.out)
