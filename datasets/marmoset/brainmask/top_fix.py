"""Fix the brain mask near the air bubble (top slices).
  z in [Z1, Z2): per slice, stronger opening (cuts streaks), regrow in mask
  z in [0, Z1):  track the brain tip upward: keep the bright blob that
                 overlaps the tip in the slice below (bubble rim never does)
Writes /local/vnikitin_brain_final.npy and a figure; --check only plots."""
import glob, sys, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
Z1,Z2,MARG=100,200,0.40e-5
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
orig=mask.copy()
def prep(k):
    a=tifffile.imread(fs[k]); inside=ndi.binary_erosion(a!=0,iterations=20); s=ndi.gaussian_filter(a,2)
    liq=inside&~ndi.binary_dilation(mask[k],iterations=15)&(s>1.5e-5)
    L=np.median(s[liq]) if liq.sum()>1000 else 3.3e-5
    return a,s,inside,L
for k in range(Z1,Z2):
    a,s,inside,L=prep(k)
    m=mask[k]&(s>L+MARG)
    o=ndi.binary_opening(m,iterations=10)
    lab,n=ndi.label(o); sz=np.bincount(lab.ravel()); sz[0]=0
    o=np.isin(lab,np.where(sz>=max(1500,0.05*sz.max()))[0]) if n else o
    mask[k]=ndi.binary_fill_holes(ndi.binary_dilation(o,iterations=10,mask=m))
prev=mask[Z1]
for k in range(Z1-1,-1,-1):
    a,s,inside,L=prep(k)
    m=ndi.binary_opening((s>L+MARG)&inside,iterations=3)
    lab,n=ndi.label(m)
    ids=np.unique(lab[prev&(lab>0)])
    cur=ndi.binary_fill_holes(np.isin(lab,ids)) if len(ids) else np.zeros_like(m)
    # a blob much larger than the tip below is the bubble rim joining in: stop
    if cur.sum()>3*max(prev.sum(),2000): cur=np.zeros_like(m)
    mask[k]=cur; prev=cur if cur.any() else prev
    if k%10==0: print(k, int(cur.sum()), flush=True)
lab,n=ndi.label(mask); sz=np.bincount(lab.ravel()); sz[0]=0; mask=lab==np.argmax(sz); del lab
print(f"mask {orig.mean():.4f} -> {mask.mean():.4f}; top slice {int(mask.any((1,2)).argmax())}",flush=True)
np.save("/local/vnikitin_brain_final.npy",np.packbits(mask))
lo,hi=-6e-6,5.1e-5
ks=[5,20,40,60,90,120,169,180,200,260]
fig,ax=plt.subplots(2,len(ks),figsize=(6*len(ks),12))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k]); ax[0,j].imshow(a,cmap="gray",vmin=lo,vmax=hi)
    ax[0,j].contour(orig[k],[0.5],colors="c",linewidths=0.6); ax[0,j].contour(mask[k],[0.5],colors="r",linewidths=0.8)
    ax[0,j].set_title(f"{k}: cyan before, red after"); ax[1,j].imshow(np.where(mask[k],a,0),cmap="gray",vmin=lo,vmax=hi)
plt.tight_layout(); plt.savefig(W+"/top_fix.png",dpi=28)
