import h5py, numpy as np, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
D="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/"
fs=["mouse_brain_L%d_r1_s1_%d.h5"%(i,218+i) for i in (1,2,3,4)]
fig,ax=plt.subplots(2,4,figsize=(20,12))
for j,f in enumerate(fs):
    h=h5py.File(D+f)
    fl=np.median(h["exchange/data_white"][:5].astype(np.float32),0)
    dk=np.median(h["exchange/data_dark"][:3].astype(np.float32),0) if "data_dark" in h["exchange"] and h["exchange/data_dark"].shape[0] else 0
    n=h["exchange/data"].shape[0]
    for i,k in enumerate((0,n//2)):
        p=(h["exchange/data"][k].astype(np.float32)-dk)/np.maximum(fl-dk,1)
        ax[i,j].imshow(p[::4,::4],cmap="gray",vmin=0.3,vmax=1.1); ax[i,j].set_title("%s ang %d"%(f[:14],k))
    print(f, n, h["exchange/theta"][[0,n//2,-1]] if "theta" in h["exchange"] else "")
plt.tight_layout(); plt.savefig("/data2/peek_mouse.png",dpi=50)
