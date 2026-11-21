"""Per position: the same crops of the full-res try slice at the overlap axis -1/0/+1 and the entropy axis."""
import glob, os, re, numpy as np, tifffile, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
A = "/home/beams2/VNIKITIN/mosaic_runs/axes_full"
PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "png_axes_full")
H = 4852
ov = {}
for l in open(f"{A}/overlap_all.txt"):
    _, s, row, c, q = l.split(); ov[(s, int(row))] = float(c)
en = {}
for l in open(f"{A}/fit.log"):
    m = re.match(r"scan (\d+) row\s+(\d+): best\s+([\d.]+)", l)
    if m: en[(m.group(1), int(m.group(2)))] = float(m.group(3))
for d in sorted(glob.glob(f"{A}/0??_0.?")):
    s, ns = os.path.basename(d).split("_"); row = int(float(ns) * (H - 1))
    fs = glob.glob(f"{d}/try/*.tiff")
    cs = {round(float(re.search(r"center([0-9.]+?)\.tiff", f).group(1)) * 2) / 2: f for f in fs}
    co, ce = ov[(s, row)], en[(s, row)]
    want = [(round(co * 2) / 2 + dd, f"overlap{'+' if dd > 0 else ''}{dd:g}" if dd else "overlap") for dd in (-1, 0, 1)] + [(round(ce * 2) / 2, "entropy")]
    im0 = tifffile.memmap(cs[min(cs, key=lambda c: abs(c - co))], mode="r"); n = im0.shape[0]; c = n // 2
    # native-resolution tiles (1 screen pixel = 1 detector pixel): rows = regions, columns = axes
    regions = [(c + 700, c + 700), (c - 1500, c + 300), (c + 300, c - 2600)]
    T = 300
    rows_img = []
    for (yy, xx) in regions:
        ref = np.asarray(im0[yy:yy + T, xx:xx + T]); lo, hi = np.percentile(ref, [0.5, 99.5])
        tiles = []
        for cc, lab in want:
            k = min(cs, key=lambda x: abs(x - cc))
            t = np.clip((np.asarray(tifffile.memmap(cs[k], mode="r")[yy:yy + T, xx:xx + T]) - lo) / (hi - lo), 0, 1)
            tiles += [t, np.ones((T, 6))]
        rows_img += [np.hstack(tiles), np.ones((6, (T + 6) * len(want)))]
    img = np.vstack(rows_img)
    plt.imsave(f"{PNG}/native_{s}_row{row:04d}.png", img, cmap="gray", vmin=0, vmax=1)
    with open(f"{PNG}/native_{s}_row{row:04d}.txt", "w") as fo:
        fo.write("columns: " + ", ".join(f"{lab}={min(cs, key=lambda x: abs(x - cc)):.1f}" for cc, lab in want) + "\n")
print("done")
