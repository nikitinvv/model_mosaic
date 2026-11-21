import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
def f(k):
    a=tifffile.imread(fs[k]); inside=a!=0
    dist=ndi.distance_transform_edt(inside)                      # px to the cut edge
    s=ndi.gaussian_filter(a,2)
    bright=(s>3.95e-5)&inside&~mask[k]                            # brain-like but not in mask
    near=bright&(dist<60)
    # only bright stuff connected to the mask (cut-off brain), not isolated specks
    lab,n=ndi.label(near|mask[k]); ids=np.unique(lab[mask[k]])
    cut=near&np.isin(lab,ids)
    return int(cut.sum()), int((mask[k]&(dist<40)).sum())
R=np.array(list(ThreadPoolExecutor(32).map(f,range(220,nz))))
z=np.arange(220,nz)
print("slices with >2000 cut-off bright px near edge:", (R[:,0]>2000).sum())
top=z[np.argsort(R[:,0])[::-1][:12]]; print("worst:", sorted(top.tolist()))
np.save(W+"/edge_check.npy",np.c_[z,R])
ks=sorted(top[:8].tolist())
lo,hi=-6e-6,5.1e-5
fig,ax=plt.subplots(2,4,figsize=(28,14))
for a,k in zip(ax.flat,ks):
    im=tifffile.imread(fs[k]); a.imshow(im,cmap="gray",vmin=2.7e-5,vmax=5.2e-5)
    a.contour(mask[k],[0.5],colors="r",linewidths=0.8); a.set_title(f"slice {k} (crop numbering)")
plt.tight_layout(); plt.savefig(W+"/edge_check.png",dpi=32)
fig,ax=plt.subplots(1,1,figsize=(14,4)); ax.plot(z,R[:,0]); ax.set_xlabel("slice"); ax.set_ylabel("cut-off bright px near edge")
plt.tight_layout(); plt.savefig(W+"/edge_check_curve.png",dpi=50)
