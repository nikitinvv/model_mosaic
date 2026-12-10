import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
def air(k):
    a=tifffile.imread(fs[k]); inside=ndi.binary_erosion(a!=0,iterations=10)
    return int((inside&(ndi.gaussian_filter(a,2)<1.5e-5)).sum())
A=np.array(list(ThreadPoolExecutor(32).map(air,range(400))))
last=int(np.where(A>200)[0].max()); print("last slice with air:",last, "air px around:",A[last-5:last+3])
lo,hi=-6e-6,5.1e-5
ks=list(range(last-10,last+41,10))
fig,ax=plt.subplots(2,len(ks),figsize=(6*len(ks),12))
for j,k in enumerate(ks):
    a=tifffile.imread(fs[k]); ax[0,j].imshow(a,cmap="gray",vmin=lo,vmax=hi); ax[0,j].contour(mask[k],[0.5],colors="r",linewidths=0.8)
    ax[0,j].set_title(f"slice {k}"); ax[1,j].imshow(np.where(mask[k],a,0),cmap="gray",vmin=lo,vmax=hi)
plt.tight_layout(); plt.savefig(W+"/find_top.png",dpi=28)
