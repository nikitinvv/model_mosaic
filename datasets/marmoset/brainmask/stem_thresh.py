"""Remove dark attachments along the brain stem at the top: in slices < Z1 and
x > X0 (stem area), drop masked pixels with smoothed value < T; keep the part
connected to the brain; fill holes.  final2 -> final3."""
import glob, os, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
Z1,X0,T=int(os.environ.get("Z1",300)),int(os.environ.get("X0",700)),float(os.environ.get("T",3.85e-5))
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final2.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
old=mask[:Z1].copy()
def f(k):
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,2)
    m=mask[k].copy(); zone=np.zeros_like(m); zone[:,X0:]=True
    m[zone&(s<T)]=False
    m=ndi.binary_opening(m,iterations=2)|(mask[k]&~zone)
    lab,n=ndi.label(m); sz=np.bincount(lab.ravel()); sz[0]=0
    m=np.isin(lab,np.where(sz>=500)[0])
    mask[k]=ndi.binary_fill_holes(m)
list(ThreadPoolExecutor(32).map(f,range(Z1)))
lab,n=ndi.label(mask); sz=np.bincount(lab.ravel()); sz[0]=0; mask=lab==np.argmax(sz); del lab
print(f"removed {int((old&~mask[:Z1]).sum())} px in top {Z1} slices; mask {mask.mean():.4f}")
np.save("/local/vnikitin_brain_final3.npy",np.packbits(mask))
ks=[20,50,65,80,100,120,140,160,180,200,230,250,270,290]
fig,ax=plt.subplots(2,7,figsize=(42,12))
for aa,k in zip(ax.flat,ks):
    a=tifffile.imread(fs[k]); ys,xs=np.where(old[k]&(np.arange(nx)[None,:]>X0))
    cy,cx=(int(np.median(ys)),int(np.median(xs))) if len(ys) else (640,850)
    sl=np.s_[max(cy-230,0):cy+230,max(cx-230,0):cx+230]
    aa.imshow(a[sl],cmap="gray",vmin=3.0e-5,vmax=4.8e-5)
    aa.contour(old[k][sl],[0.5],colors="c",linewidths=0.7); aa.contour(mask[k][sl],[0.5],colors="r",linewidths=0.9); aa.set_title(f"slice {k}: cyan before, red after")
plt.tight_layout(); plt.savefig(W+"/stem_thresh.png",dpi=28)
