import numpy as np, tifffile, glob, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x/rec_bin8x8"
fs=sorted(glob.glob(D+"/rec_*.tiff")); n=len(fs)
# every 4th slice for a quick volume
v=np.stack([tifffile.imread(f) for f in fs[::4]]); np.save("/local/vnikitin_v4.npy", v)
lo,hi=np.percentile(v[:, ::4, ::4],[1,99.5]); print(n, v.shape, lo, hi)
fig,ax=plt.subplots(2,4,figsize=(24,12))
for a,z in zip(ax.flat[:6], np.linspace(0.08,0.92,6)):
    k=int(z*len(v)); a.imshow(v[k],cmap="gray",vmin=lo,vmax=hi); a.set_title(f"slice {k*4}")
ax.flat[6].imshow(v[:, v.shape[1]//2],cmap="gray",vmin=lo,vmax=hi,aspect=4); ax.flat[6].set_title("XZ")
ax.flat[7].imshow(v[:, :, v.shape[2]//2],cmap="gray",vmin=lo,vmax=hi,aspect=4); ax.flat[7].set_title("YZ")
plt.tight_layout(); plt.savefig("/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask/look.png",dpi=50)
