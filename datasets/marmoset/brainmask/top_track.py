"""Segment the top slices (air bubble, streaks) by tracking the brain upward
from ZS, where the watershed mask is clean.  Per slice k < ZS:
  cand  = brighter than the slice's liquid by MARG, inside, > AIRM px from air
  core  = disk opening (radius R) of cand: removes streaks / rims
  keep  = core pieces overlapping the (slightly dilated) mask of slice k+1;
          a piece much larger than that is clipped to it
  mask  = keep regrown by GROW px inside the bright region (incl. near air)
Then 3D smoothing of the mask over the top region.  Input/output:
/local/vnikitin_brain_final.npy (z >= ZS unchanged)."""
import glob, os, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
ZS,MARG,AIRM,R,GROW=int(os.environ.get("ZS",225)),0.40e-5,15,20,25
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
# z >= ZS: watershed mask with the wall-band fix (top was zeroed there before); z < ZS: rebuilt here
wsm=np.unpackbits(np.load("/local/vnikitin_brain_ws_post.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
mask=np.unpackbits(np.load("/local/vnikitin_brain_final.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
mask[:ZS]=False
def dopen(m,r):
    core=ndi.distance_transform_edt(m)>r
    return ndi.distance_transform_edt(~core)<=r if core.any() else np.zeros_like(m)
prev=mask[ZS]
for k in range(ZS-1,-1,-1):
    a=tifffile.imread(fs[k]); inside=a!=0; s=ndi.gaussian_filter(a,2)
    dist=ndi.distance_transform_edt(inside)
    air=inside&(s<1.5e-5)
    nearair=ndi.distance_transform_edt(~air)<=AIRM if air.any() else np.zeros_like(air)
    liq=(dist>30)&~nearair&~ndi.binary_dilation(prev,iterations=20)&~air
    L=np.median(s[liq]) if liq.sum()>2000 else 3.3e-5
    bright=inside&(s>L+MARG)
    core=dopen(bright&~nearair&(dist>8),R)
    lab,n=ndi.label(core)
    pd=ndi.binary_dilation(prev,iterations=6)
    keep=np.zeros_like(core)
    for i in np.unique(lab[pd&(lab>0)]):
        piece=lab==i
        if piece.sum()>1.6*max(prev.sum(),3000): piece&=pd          # bubble floor etc.: clip
        keep|=piece
    m=ndi.binary_dilation(keep,iterations=GROW,mask=bright)|keep
    m=ndi.binary_fill_holes(m)
    mask[k]=m
    if m.any(): prev=m
    if k%20==0: print(k,"L %.2e"%L,int(m.sum()),flush=True)
# 3D smoothing over the top region (blend into the rest)
z1=ZS+20
sm=ndi.gaussian_filter(mask[:z1].astype(np.float32),(2,1.5,1.5))>0.5
mask[:ZS]=sm[:ZS]
lab,n=ndi.label(mask); sz=np.bincount(lab.ravel()); sz[0]=0; mask=lab==np.argmax(sz); del lab
print(f"top slice with brain {int(mask.any((1,2)).argmax())}, mask {mask.mean():.4f}",flush=True)
np.save("/local/vnikitin_brain_final2.npy",np.packbits(mask))
ks=[3,15,30,45,60,80,100,130,160,180,200,215]
fig,ax=plt.subplots(3,4,figsize=(28,21))
for aa,k in zip(ax.flat,ks):
    a=tifffile.imread(fs[k]); aa.imshow(a,cmap="gray",vmin=-6e-6,vmax=5.1e-5)
    aa.contour(wsm[k],[0.5],colors="c",linewidths=0.6); aa.contour(mask[k],[0.5],colors="r",linewidths=0.9); aa.set_title(f"slice {k}: cyan watershed, red tracked")
plt.tight_layout(); plt.savefig(W+"/top_track.png",dpi=30)
v=np.stack([tifffile.imread(fs[z]) for z in range(0,400)])
fig,ax=plt.subplots(2,2,figsize=(20,12))
for j,(img,mk,t) in enumerate([(v[:,:,700],mask[:400,:,700],"YZ x=700"),(v[:,640],mask[:400,640],"XZ y=640")]):
    ax[0,j].imshow(img,cmap="gray",vmin=-6e-6,vmax=5.1e-5); ax[0,j].contour(mk,[0.5],colors="r",linewidths=0.8); ax[0,j].set_title(t)
    ax[1,j].imshow(np.where(mk,img,0),cmap="gray",vmin=2.7e-5,vmax=5.2e-5)
plt.tight_layout(); plt.savefig(W+"/top_track_sec.png",dpi=40)
