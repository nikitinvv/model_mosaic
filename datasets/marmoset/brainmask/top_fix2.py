"""Top slices (near the air bubble): per slice, mask pieces that touch air
(bubble) get a disk opening of radius R (cuts streaks and the bubble rim, the
brain tip is thicker), then the tip is tracked upward from Z2 so only blobs
overlapping the tip in the slice below are kept."""
import glob, numpy as np, tifffile, matplotlib, os
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
Z2,R,MARG=int(os.environ.get("Z2",230)),float(os.environ.get("R",25)),0.40e-5
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
orig=mask.copy()
def dopen(m,r):
    if not m.any(): return m
    core=ndi.distance_transform_edt(m)>r
    return ndi.distance_transform_edt(~core)<=r if core.any() else np.zeros_like(m)
prev=None
for k in range(Z2,-1,-1):
    a=tifffile.imread(fs[k]); inside=a!=0; s=ndi.gaussian_filter(a,2)
    air=ndi.binary_dilation(inside&(s<1.5e-5),iterations=8)            # bubble + margin
    liq=ndi.binary_erosion(inside,iterations=20)&~ndi.binary_dilation(orig[k],iterations=15)&~air
    L=np.median(s[liq]) if liq.sum()>1000 else 3.3e-5
    m=orig[k] | (ndi.binary_erosion(inside,iterations=20)&(s>L+MARG)&~air) if k<100 else orig[k].copy()
    lab,n=ndi.label(m)
    touch=np.unique(lab[air&(lab>0)])
    if len(touch):
        bad=np.isin(lab,touch); m=(m&~bad)|dopen(bad,R)
    m=ndi.binary_fill_holes(m)
    if prev is not None and k<Z2:
        lab,n=ndi.label(m); ids=np.unique(lab[prev&(lab>0)])
        # below slice 160 other brain pieces appear: only constrain the tip zone
        if k<160: m=np.isin(lab,ids) if len(ids) else np.zeros_like(m)
    mask[k]=m
    if m.any(): prev=m
    if k%20==0: print(k,int(orig[k].sum()),"->",int(m.sum()),flush=True)
lab,n=ndi.label(mask); sz=np.bincount(lab.ravel()); sz[0]=0; mask=lab==np.argmax(sz); del lab
print(f"mask {orig.mean():.4f} -> {mask.mean():.4f}; top slice {int(mask.any((1,2)).argmax())}",flush=True)
np.save("/local/vnikitin_brain_final.npy",np.packbits(mask))
lo,hi=-6e-6,5.1e-5
ks=[5,20,40,60,90,120,169,180,200,230]
fig,ax=plt.subplots(2,len(ks),figsize=(6*len(ks),12))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k]); ax[0,j].imshow(a,cmap="gray",vmin=lo,vmax=hi)
    ax[0,j].contour(orig[k],[0.5],colors="c",linewidths=0.6); ax[0,j].contour(mask[k],[0.5],colors="r",linewidths=0.8)
    ax[0,j].set_title(f"{k}: cyan before, red after"); ax[1,j].imshow(np.where(mask[k],a,0),cmap="gray",vmin=lo,vmax=hi)
plt.tight_layout(); plt.savefig(W+"/top_fix2.png",dpi=28)
