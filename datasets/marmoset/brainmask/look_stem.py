import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final2.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
ks=[5,20,35,50,65,80,100,120,140,160,180,200,215,230]
fig,ax=plt.subplots(2,7,figsize=(42,12))
for aa,k in zip(ax.flat,ks):
    a=tifffile.imread(fs[k]); ys,xs=np.where(mask[k])
    if len(ys)==0: continue
    # zoom on the stem (the piece right of centre)
    cy,cx=int(np.median(ys[xs>650])) if (xs>650).any() else 640, int(np.median(xs[xs>650])) if (xs>650).any() else 850
    sl=np.s_[max(cy-220,0):cy+220,max(cx-220,0):cx+220]
    aa.imshow(np.where(mask[k],a,np.nan)[sl],cmap="gray",vmin=3.0e-5,vmax=4.8e-5)
    aa.contour(mask[k][sl],[0.5],colors="r",linewidths=0.8); aa.set_title(f"slice {k}")
    v=a[mask[k]]; print(k,"masked pct 2/10/50:",np.round(np.percentile(v,[2,10,50])*1e5,2))
plt.tight_layout(); plt.savefig(W+"/look_stem.png",dpi=28)
