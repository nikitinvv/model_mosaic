"""Rebuild the brain mask at both ends of the volume by slice-to-slice
tracking from where the watershed mask is clean:
  top:    from ZS upward (air bubble, rims, streak from the small bubble)
  bottom: from ZB downward to the container floor
Per slice: cand = brighter than the slice's liquid by MARG, inside, away from
air; disk opening (radius R; RS for pieces touching the bubble zone, cuts the
streak); keep pieces overlapping the previous slice (a piece much larger than
it is clipped to it); regrow GROW px inside the bright region; fill holes.
Then 3D smoothing over both end regions."""
import glob, os, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
ZS,ZB=225,1700
MARG,AIRM,R,RS,GROW=0.40e-5,15,20,35,25
SDT=float(os.environ.get('SDT',0.55e-6))
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
WS=np.unpackbits(np.load('/local/vnikitin_brain_ws_post.npy'))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
mask[:ZS]=False; mask[ZB+1:]=False
def dopen(m,r):
    core=ndi.distance_transform_edt(m)>r
    return ndi.distance_transform_edt(~core)<=r if core.any() else np.zeros_like(m)
def step(k,prev,streak_zone,bottom=False):
    a=tifffile.imread(fs[k]); inside=a!=0; s=ndi.gaussian_filter(a,2)
    dist=ndi.distance_transform_edt(inside)
    air=inside&(s<1.5e-5)
    da=ndi.distance_transform_edt(~air) if air.any() else np.full(a.shape,1e9)
    nearair=da<=AIRM
    # distance to the main bubble (largest air piece), not to tiny pockets
    if air.any():
        al,an=ndi.label(air); asz=np.bincount(al.ravel()); asz[0]=0
        db=ndi.distance_transform_edt(al!=np.argmax(asz))
    else:
        db=np.full(a.shape,1e9)
    liq=(dist>30)&~nearair&~ndi.binary_dilation(prev,iterations=20)&~air
    L=np.median(s[liq]) if liq.sum()>2000 else 3.4e-5
    bright=inside&(s>L+MARG)
    cand=bright&~nearair&(dist>8)
    if streak_zone or bottom:
        # artifacts (streak, ring-centre blob) are smooth, brain has texture:
        # local std (9 px), averaged; near the small bubble only at the top
        m1=ndi.uniform_filter(a,9); m2=ndi.uniform_filter(a*a,9)
        sd=ndi.gaussian_filter(np.sqrt(np.maximum(m2-m1*m1,0)),6)
        tex=(sd>SDT)|(s>L+0.85e-5)
        cand&=tex if bottom else (tex|(db>700))
    core=dopen(cand,R)
    if streak_zone and air.any():
        # pieces reaching the small bubble get the stronger opening
        lab,n=ndi.label(core); zone=da<=80
        for i in np.unique(lab[zone&(lab>0)]):
            piece=lab==i; core=(core&~piece)|dopen(piece,RS)
    lab,n=ndi.label(core)
    pd=ndi.binary_dilation(prev,iterations=6)
    keep=np.zeros_like(core)
    for i in np.unique(lab[pd&(lab>0)]):
        piece=lab==i
        if piece.sum()>1.6*max(prev.sum(),3000): piece&=pd
        keep|=piece
    grow_in=(cand if (streak_zone or bottom) else bright&(da>3))
    m=ndi.binary_dilation(keep,iterations=GROW,mask=grow_in)|keep
    return ndi.binary_fill_holes(m),L,db
prev=mask[ZS]
for k in range(ZS-1,-1,-1):
    m,L,da=step(k,prev,streak_zone=(100<=k<ZS))
    if 110<=k<ZS:
        # watershed pieces separate from the tracked tip (darker tissue the
        # threshold misses) that continue the mask of the slice below
        wl,wn=ndi.label(WS[k]); near=ndi.binary_dilation(m,iterations=5)
        touch=set(np.unique(wl[near&(wl>0)])); cont=set(np.unique(wl[mask[k+1]&(wl>0)]))
        add=[i for i in cont-touch if i>0]
        if add: m|=np.isin(wl,add)
    mask[k]=m
    if m.any(): prev=m
    if k%25==0: print("top",k,"L %.2e"%L,int(m.sum()),flush=True)
prev=mask[ZB]
for k in range(ZB+1,nz):
    m,L,_=step(k,prev,streak_zone=False,bottom=True); mask[k]=m
    if m.any(): prev=m
    if k%10==0 or k==nz-1: print("bottom",k,"L %.2e"%L,int(m.sum()),flush=True)
# thin horizontal sheets (bubble floor) at the top: vertical opening
top=mask[:130]; vo=ndi.binary_opening(top,structure=np.ones((9,1,1),bool))
vo[120:]=top[120:]; mask[:130]=vo
for z0,z1 in [(0,ZS+20),(ZB-20,nz)]:
    mask[z0:z1]=ndi.gaussian_filter(mask[z0:z1].astype(np.float32),(2,1.5,1.5))>0.5
lab,n=ndi.label(mask); sz=np.bincount(lab.ravel()); sz[0]=0; mask=lab==np.argmax(sz); del lab
zs=np.where(mask.any((1,2)))[0]; print(f"brain slices {zs[0]}..{zs[-1]}, mask {mask.mean():.4f}",flush=True)
np.save("/local/vnikitin_brain_final2.npy",np.packbits(mask))
ks=[10,40,55,60,100,160,200,215,224,1720,1735,1742,1746,1750]
fig,ax=plt.subplots(2,7,figsize=(42,12))
for aa,k in zip(ax.flat,ks):
    a=tifffile.imread(fs[k]); aa.imshow(a,cmap="gray",vmin=-6e-6,vmax=5.1e-5)
    aa.contour(mask[k],[0.5],colors="r",linewidths=0.9); aa.set_title(f"slice {k}")
plt.tight_layout(); plt.savefig(W+"/ends_track.png",dpi=25)
fig,ax=plt.subplots(2,2,figsize=(24,14))
for j,(xs,t) in enumerate([(np.s_[:, :, 700],"YZ x=700"),(np.s_[:, 640],"XZ y=640")]):
    img=np.stack([tifffile.imread(fs[z])[xs[1:]] for z in range(nz)])
    ax[0,j].imshow(img,cmap="gray",vmin=-6e-6,vmax=5.1e-5,aspect=0.5); ax[0,j].contour(mask[xs],[0.5],colors="r",linewidths=0.6); ax[0,j].set_title(t)
    ax[1,j].imshow(np.where(mask[xs],img,0),cmap="gray",vmin=2.7e-5,vmax=5.2e-5,aspect=0.5)
plt.tight_layout(); plt.savefig(W+"/ends_track_sec.png",dpi=35)
