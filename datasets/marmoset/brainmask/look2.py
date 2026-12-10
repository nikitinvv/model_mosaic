import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
v=np.load("/local/vnikitin_v4.npy")
lo,hi=-6e-6,5.1e-5
yy,xx=np.mgrid[:1536,:1536]; r=np.hypot(yy-768,xx-768)
s=ndi.gaussian_filter(v[::2,::2,::2],1.5)
inner=r[::2,::2]<600
h,e=np.histogram(s[:,inner],bins=300,range=(lo,hi))
fig,ax=plt.subplots(3,4,figsize=(24,18))
ax[0,0].semilogy(e[:-1],h); ax[0,0].set_title("hist inner r<600")
ks=[0,10,20,30,40,60,380,410,430,445,460,470]
for a,k in zip(ax.flat[1:],ks[1:]+[ks[0]]):
    k=min(k,len(v)-1); a.imshow(v[k],cmap="gray",vmin=lo,vmax=hi); a.set_title(f"slice {k*4}")
plt.tight_layout(); plt.savefig(W+"/look2.png",dpi=45)
# radial profile of median intensity at mid slice
m=np.median(v[200:260],0); prof=ndi.mean(m, (r//4).astype(int), np.arange(0,200))
print(" ".join(f"{i*4}:{p:.2e}" for i,p in enumerate(prof) if i%5==0))
