import h5py, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
D="/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/big_sandstone_full2_104_121_stitched"
d=h5py.File(D+"/rec.h5","r")["exchange/data"]; nz,ny,nx=d.shape; print(d.shape)
empty=[]
for b in range(0,nz,128):
    z=min(b+64,nz-1)
    if not np.any(d[z, ny//2, ::97]): empty.append(z)
print("blocks checked",len(range(0,nz,128)),"empty:",empty)
ks=[500,5000,10000,15000,19500]
fig,ax=plt.subplots(1,len(ks),figsize=(8*len(ks),8))
for a,k in zip(ax,ks):
    im=d[k, ::16, ::16]; lo,hi=np.percentile(im[im!=0],[1,99.5]) if (im!=0).any() else (0,1)
    a.imshow(im,cmap="gray",vmin=lo,vmax=hi); a.set_title(f"slice {k} (1/16)")
plt.tight_layout(); plt.savefig("/home/beams2/VNIKITIN/mosaic_modeling/datasets/big_sandstone2/rec_check.png",dpi=30)
