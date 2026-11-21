"""Restore brain cut off near the container wall: per slice, add brain-bright
pixels in the wall band (<BAND px from the cut edge) that lie within GROW px
of the mask; fill holes.  Saves /local/vnikitin_brain_final.npy + figure."""
import glob, os, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
BAND,GROW,MARG,BZ0=60,45,0.40e-5,220
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
mask[:BZ0]=False
new=mask.copy()
def f(k):
    if not mask[k].any(): return 0
    a=tifffile.imread(fs[k]); inside=a!=0; s=ndi.gaussian_filter(a,2)
    dist=ndi.distance_transform_edt(inside)
    liq=(dist>BAND)&~ndi.binary_dilation(mask[k],iterations=15)
    L=np.median(s[liq]) if liq.sum()>1000 else 3.5e-5
    cand=inside&(dist<BAND)&(s>L+MARG)&(ndi.distance_transform_edt(~mask[k])<=GROW)
    lab,n=ndi.label(cand|mask[k]); ids=np.unique(lab[mask[k]])
    m=mask[k]|(cand&np.isin(lab,ids))
    m=ndi.binary_closing(m,iterations=2)&inside|mask[k]
    new[k]=ndi.binary_fill_holes(m)
    return int(new[k].sum()-mask[k].sum())
added=np.array(list(ThreadPoolExecutor(32).map(f,range(nz))))
print("added px total",added.sum(),"max/slice",added.max(),"at",added.argmax(),flush=True)
np.save("/local/vnikitin_brain_final.npy",np.packbits(new))
ks=[450,600,720,800,880,1000]
fig,ax=plt.subplots(2,len(ks),figsize=(7*len(ks),14))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k])
    for i,(zoom,t) in enumerate([(np.s_[:,:],"full"),(None,"zoom")]):
        aa=ax[i,j]; aa.imshow(a,cmap="gray",vmin=2.7e-5,vmax=5.2e-5)
        aa.contour(mask[k],[0.5],colors="c",linewidths=0.8); aa.contour(new[k],[0.5],colors="r",linewidths=0.8)
        if i==1:   # zoom on the part of the mask closest to the edge
            d=ndi.distance_transform_edt(a!=0); yy,xx=np.where(new[k]&~mask[k]) if (new[k]&~mask[k]).any() else np.where(mask[k])
            c=np.argmin(d[yy,xx]); cy,cx=yy[c],xx[c]; aa.set_xlim(cx-200,cx+200); aa.set_ylim(cy+200,cy-200)
        aa.set_title(f"slice {k} {t}: cyan before, red after")
plt.tight_layout(); plt.savefig(W+"/edge_fix.png",dpi=30)
