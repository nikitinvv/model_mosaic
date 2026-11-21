import numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
D="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x/rec_bin8x8"
ks=[1700,1730,1745,1752,1760,1775,1790,1805,1815,1822]
fig,ax=plt.subplots(2,5,figsize=(35,14))
for a,k in zip(ax.flat,ks):
    im=tifffile.imread(f"{D}/rec_{k:05d}.tiff")[300:1250,300:1250]
    a.imshow(ndi.gaussian_filter(im,1),cmap="gray",vmin=3.3e-5,vmax=4.8e-5); a.set_title(f"slice {k}")
plt.tight_layout(); plt.savefig(W+"/bottom.png",dpi=28)
v=np.stack([tifffile.imread(f"{D}/rec_{z:05d}.tiff")[:,700] for z in range(1500,1881)])
w=np.stack([tifffile.imread(f"{D}/rec_{z:05d}.tiff")[700] for z in range(1500,1881)])
fig,ax=plt.subplots(1,2,figsize=(24,8))
ax[0].imshow(v,cmap="gray",vmin=3.0e-5,vmax=4.8e-5,extent=[0,1536,1881,1500]); ax[0].set_title("YZ x=700, slices 1500-1880")
ax[1].imshow(w,cmap="gray",vmin=3.0e-5,vmax=4.8e-5,extent=[0,1536,1881,1500]); ax[1].set_title("XZ y=700")
plt.tight_layout(); plt.savefig(W+"/bottom_sec.png",dpi=40)
