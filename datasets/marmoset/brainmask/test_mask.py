import numpy as np, matplotlib, sys
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
v=np.load("/local/vnikitin_v4.npy")[:, ::2, ::2]          # z step 4, xy step 2 -> (471,768,768), voxel 2x anisotropic in z
lo,hi=-6e-6,5.1e-5
T=float(sys.argv[1]) if len(sys.argv)>1 else 3.85e-5
yy,xx=np.mgrid[:768,:768]; r=np.hypot(yy-384,xx-384)
s=ndi.gaussian_filter(v,(0.75,1.5,1.5))
m=(s>T)&(r<320)[None]
m=ndi.binary_opening(m,iterations=2)
lab,n=ndi.label(m); sz=np.bincount(lab.ravel()); sz[0]=0
order=np.argsort(sz)[::-1][:12]
print("n comps",n,"largest:",[(int(i),int(sz[i])) for i in order])
keep=np.zeros(n+1,bool); keep[order[0]]=True; keep[sz>0.01*sz[order[0]]]=True
mk=keep[lab]
print("kept",int(keep.sum()),"frac of largest", [round(sz[i]/sz[order[0]],4) for i in order])
np.save("/local/vnikitin_m.npy",mk)
ks=[10,20,30,40,60,120,200,300,380,410,430,445]
fig,ax=plt.subplots(3,4,figsize=(24,18))
for a,k in zip(ax.flat,ks):
    a.imshow(v[k],cmap="gray",vmin=lo,vmax=hi); a.contour(mk[k],[0.5],colors="r",linewidths=0.8)
    a.contour(m[k]&~mk[k],[0.5],colors="c",linewidths=0.6); a.set_title(f"slice {k*4}")
plt.tight_layout(); plt.savefig(W+"/test_mask.png",dpi=45)
