import glob, numpy as np, tifffile, matplotlib
from scipy import ndimage as ndi
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_crop/rec_*.tiff")); nz=len(fs); ny,nx=tifffile.imread(fs[0]).shape
mask=np.unpackbits(np.load("/local/vnikitin_brain_final3.npy"))[:nz*ny*nx].reshape(nz,ny,nx).astype(bool)
cnt=[]
for k in range(0,420,4):
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,3); m=mask[k].copy(); m[:,:700]=False
    edge=m&~ndi.binary_erosion(m,iterations=12)          # rim band of the stem
    cnt.append((k,int((edge&(s<3.9e-5)).sum()),int((edge&(s<3.8e-5)).sum())))
cnt=np.array(cnt); print("slice, dark rim px <3.9, <3.8 (top 12):"); print(cnt[np.argsort(cnt[:,1])[::-1][:12]])
ks=[int(x) for x in cnt[np.argsort(cnt[:,1])[::-1][:7],0]]+[30,60,90,150,200,260,320]
fig,ax=plt.subplots(2,7,figsize=(42,12))
for aa,k in zip(ax.flat,sorted(ks)[:14]):
    a=tifffile.imread(fs[k]); s=ndi.gaussian_filter(a,3); m=mask[k]
    ys,xs=np.where(m&(np.arange(nx)[None,:]>700)); cy,cx=(int(np.median(ys)),int(np.median(xs))) if len(ys) else (640,850)
    sl=np.s_[max(cy-240,0):cy+240,max(cx-240,0):cx+240]
    aa.imshow(np.where(m,a,np.nan)[sl],cmap="gray",vmin=3.4e-5,vmax=4.8e-5)
    aa.contour((m&(s<3.9e-5))[sl],[0.5],colors="r",linewidths=0.6); aa.set_title(f"slice {k}: red = masked & <3.9e-5")
plt.tight_layout(); plt.savefig(W+"/stem_left.png",dpi=28)
