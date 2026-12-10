import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final2.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
wsm=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
fig,ax=plt.subplots(2,4,figsize=(36,14))
for j,(z0,z1,t) in enumerate([(0,300,"top"),(1550,nz,"bottom")]):
    ax[j,0].imshow(mask[z0:z1].sum(1),aspect=1,extent=[0,nx,z1,z0]); ax[j,0].set_title(f"{t}: mask summed over y (XZ proj)")
    ax[j,1].imshow(mask[z0:z1].sum(2),aspect=1,extent=[0,ny,z1,z0]); ax[j,1].set_title(f"{t}: summed over x (YZ proj)")
    ax[j,2].imshow(wsm[z0:z1].sum(1),aspect=1,extent=[0,nx,z1,z0]); ax[j,2].set_title(f"{t}: watershed XZ proj")
    ax[j,3].plot(np.arange(z0,z1),mask[z0:z1].sum((1,2)),label="final"); ax[j,3].plot(np.arange(z0,z1),wsm[z0:z1].sum((1,2)),label="watershed"); ax[j,3].legend(); ax[j,3].set_title("area per slice")
plt.tight_layout(); plt.savefig(W+"/diag_ends.png",dpi=25)
ks=[150,190,205,215,224,230,1720,1735,1742,1746,1749,1751]
fig,ax=plt.subplots(2,6,figsize=(42,14))
for aa,k in zip(ax.flat,ks):
    a=tifffile.imread(fs[k]); aa.imshow(a,cmap="gray",vmin=2.9e-5,vmax=4.9e-5)
    aa.contour(wsm[k],[0.5],colors="c",linewidths=0.6); aa.contour(mask[k],[0.5],colors="r",linewidths=0.9); aa.set_title(f"slice {k}: cyan ws, red final")
plt.tight_layout(); plt.savefig(W+"/diag_slices.png",dpi=25)
