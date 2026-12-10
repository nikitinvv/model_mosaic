import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
ks=[20,40,60,100,140,169,180,200,230,260]
lo,hi=-6e-6,5.1e-5
fig,ax=plt.subplots(3,len(ks),figsize=(6*len(ks),18))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k]); inside=ndi.binary_erosion(a!=0,iterations=20)
    s=ndi.gaussian_filter(a,2)
    liq=inside&~ndi.binary_dilation(mask[k],iterations=15)&(s>1.5e-5)   # not air
    L=np.median(s[liq]) if liq.sum()>1000 else 3.3e-5
    pr=np.percentile(s[mask[k]],[5,25,50]) if mask[k].any() else [0,0,0]
    m=mask[k]&(s>L+0.40e-5)
    m=ndi.binary_opening(m,iterations=4)
    lab,n=ndi.label(m); sz=np.bincount(lab.ravel()); sz[0]=0
    m=np.isin(lab,np.where(sz>=max(2000,0.05*sz.max()))[0]) if n else m
    m=ndi.binary_fill_holes(ndi.binary_dilation(m,iterations=4)&mask[k])
    print(k,f"L {L:.2e} mask pct5/25/50 {pr[0]:.2e} {pr[1]:.2e} {pr[2]:.2e}")
    ax[0,j].imshow(a,cmap="gray",vmin=lo,vmax=hi); ax[0,j].contour(mask[k],[0.5],colors="c",linewidths=0.6); ax[0,j].contour(m,[0.5],colors="r",linewidths=0.8); ax[0,j].set_title(f"{k}: cyan now, red fixed")
    ax[1,j].imshow(np.where(m,a,0),cmap="gray",vmin=lo,vmax=hi)
    ax[2,j].imshow(s-L,cmap="RdBu_r",vmin=-1e-5,vmax=1e-5)
plt.tight_layout(); plt.savefig(W+"/top_fix_test.png",dpi=28)
