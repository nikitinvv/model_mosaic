"""Cut thin attachments off the watershed brain mask (bubble-rim crescent at
the top, streaks): open at 2x, keep the largest piece, regrow inside the
original mask, upsample and AND with the original."""
import glob, os, numpy as np, tifffile, matplotlib, time
from scipy import ndimage as ndi
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
OPEN=int(os.environ.get("OPEN",4)); t0=time.time()
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_ws.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
m2=mask[::2,::2,::2]
o=ndi.binary_opening(m2,iterations=OPEN)
lab,n=ndi.label(o); sz=np.bincount(lab.ravel()); sz[0]=0
print(f"opened: {n} pieces, largest {sz.max()}, next {np.sort(sz)[-4:-1][::-1]}",flush=True)
core=lab==np.argmax(sz); del lab
core=ndi.binary_dilation(core,iterations=OPEN+2,mask=m2)
up=core.repeat(2,0).repeat(2,1).repeat(2,2)[:nz,:ny,:nx]
new=mask&ndi.binary_dilation(up,iterations=1)
lab,n=ndi.label(new); sz=np.bincount(lab.ravel()); sz[0]=0; new=lab==np.argmax(sz); del lab
print(f"mask {mask.mean():.4f} -> {new.mean():.4f}  [{time.time()-t0:.0f}s]",flush=True)
np.save("/local/vnikitin_brain_ws_post.npy",np.packbits(new))
lo,hi=-6e-6,5.1e-5
ks=[20,40,60,169,180,846,1600,1740]
fig,ax=plt.subplots(3,4,figsize=(28,21))
for a,k in zip(ax.flat,ks):
    a.imshow(tifffile.imread(fs[k]),cmap="gray",vmin=lo,vmax=hi)
    a.contour(mask[k],[0.5],colors="c",linewidths=0.6); a.contour(new[k],[0.5],colors="r",linewidths=0.8)
    a.set_title(f"slice {k}: cyan v2, red post")
v=np.stack([tifffile.imread(fs[z]) for z in range(0,nz,2)])
for a,(img,mk,t) in zip(ax.flat[8:],[(v[:,ny//2],new[::2,ny//2],"XZ"),(v[:,:,nx//2],new[::2,:,nx//2],"YZ")]):
    a.imshow(img,cmap="gray",vmin=lo,vmax=hi,aspect=2); a.contour(mk,[0.5],colors="r",linewidths=0.8); a.set_title(t)
for a,(img,mk,t) in zip(ax.flat[10:],[(v[:,ny//2],new[::2,ny//2],"XZ brain"),(v[:,:,nx//2],new[::2,:,nx//2],"YZ brain")]):
    a.imshow(np.where(mk,img,0),cmap="gray",vmin=lo,vmax=hi,aspect=2); a.set_title(t)
plt.tight_layout(); plt.savefig(W+"/brain_post.png",dpi=32)
