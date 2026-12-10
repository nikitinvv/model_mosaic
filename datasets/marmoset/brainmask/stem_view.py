import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final3.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
ks=[340,400,460,560,720,800,1060,1130,1240]
fig,ax=plt.subplots(2,len(ks),figsize=(6*len(ks),12))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,3); m=mask[k]
    edge=m&~ndi.binary_erosion(m,iterations=12); d=edge&(s<3.8e-5); d[:,:700]=False
    lab,n=ndi.label(d); sz=np.bincount(lab.ravel()); sz[0]=0; d=np.isin(lab,np.where(sz>=150)[0])
    ax[0,j].imshow(a,cmap="gray",vmin=3.0e-5,vmax=4.8e-5); ax[0,j].contour(m,[0.5],colors="c",linewidths=0.5); ax[0,j].contour(d,[0.5],colors="r",linewidths=1.0); ax[0,j].set_title(f"slice {k}")
    ys,xs=np.where(d) if d.any() else (np.array([640]),np.array([900]))
    cy,cx=int(np.median(ys)),int(np.median(xs)); sl=np.s_[max(cy-150,0):cy+150,max(cx-150,0):cx+150]
    ax[1,j].imshow(a[sl],cmap="gray",vmin=3.0e-5,vmax=4.8e-5); ax[1,j].contour(m[sl],[0.5],colors="c",linewidths=0.8); ax[1,j].contour(d[sl],[0.5],colors="r",linewidths=1.0)
plt.tight_layout(); plt.savefig(W+"/stem_view.png",dpi=28)
