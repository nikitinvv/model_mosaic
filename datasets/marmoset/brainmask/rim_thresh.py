"""Remove dark rims on the brain mask (attachments along the stem, liquid film
at the container wall): pixels within RIM px of the mask edge with smoothed
value < T are dropped (z < Z1: only x > X0, the stem side, so the darker
hemisphere piece keeps its edge).  Interior untouched.  final3 -> final4."""
import glob, os, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
RIM,T,Z1,X0=12,3.8e-5,400,700
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final3.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
old=mask.copy()
def f(k):
    if not mask[k].any(): return
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,2); m=mask[k]
    rim=m&~ndi.binary_erosion(m,iterations=RIM)
    drop=rim&(s<T)
    if k<Z1: drop[:,:X0]=False
    m=m&~drop
    m=ndi.binary_opening(m,iterations=1)|(m&ndi.binary_erosion(mask[k],iterations=RIM))
    lab,n=ndi.label(m); sz=np.bincount(lab.ravel()); sz[0]=0
    mask[k]=ndi.binary_fill_holes(np.isin(lab,np.where(sz>=300)[0]))
list(ThreadPoolExecutor(32).map(f,range(nz)))
lab,n=ndi.label(mask); sz=np.bincount(lab.ravel()); sz[0]=0; mask=lab==np.argmax(sz); del lab
print(f"removed {int((old&~mask).sum())} px ({(old&~mask).sum()/old.sum()*100:.2f}% of mask)")
np.save("/local/vnikitin_brain_final4.npy",np.packbits(mask))
np.save(M+"/brain_mask_bin8_crop.npy",np.packbits(mask))        # shared copy (for bin4)
ks=[300,460,560,720,800,1060,1130]
fig,ax=plt.subplots(2,len(ks),figsize=(6*len(ks),12))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k]); d=old[k]&~mask[k]
    ax[0,j].imshow(np.where(mask[k],a,0),cmap="gray",vmin=3.0e-5,vmax=4.8e-5); ax[0,j].set_title(f"slice {k} masked")
    ys,xs=np.where(d) if d.any() else (np.array([640]),np.array([900])); cy,cx=int(np.median(ys)),int(np.median(xs))
    sl=np.s_[max(cy-150,0):cy+150,max(cx-150,0):cx+150]
    ax[1,j].imshow(a[sl],cmap="gray",vmin=3.0e-5,vmax=4.8e-5); ax[1,j].contour(old[k][sl],[0.5],colors="c",linewidths=0.8); ax[1,j].contour(mask[k][sl],[0.5],colors="r",linewidths=1.0)
    ax[1,j].set_title("cyan before, red after")
plt.tight_layout(); plt.savefig(W+"/rim_thresh.png",dpi=28)
