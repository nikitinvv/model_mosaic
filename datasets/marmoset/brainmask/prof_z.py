import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
v=np.load("/local/vnikitin_v4.npy")[:, ::2, ::2]; mk=np.load("/local/vnikitin_m.npy")
s=ndi.gaussian_filter(v,(0.75,1.5,1.5))
yy,xx=np.mgrid[:768,:768]; r=np.hypot(yy-384,xx-384)
liq=(r<315)[None]&~ndi.binary_dilation(mk,iterations=3)
rb=(r//15).astype(int); nb=22
B=np.full((len(v),nb),np.nan); BR=np.full((len(v),nb),np.nan)
for z in range(len(v)):
    for b in range(nb):
        sel=liq[z]&(rb==b)
        if sel.sum()>50: B[z,b]=np.median(s[z][sel])
        selb=mk[z]&(rb==b)
        if selb.sum()>50: BR[z,b]=np.median(s[z][selb])
np.save("/local/vnikitin_B.npy",B)
fig,ax=plt.subplots(1,3,figsize=(24,7))
im=ax[0].imshow(B.T,aspect="auto",vmin=3.2e-5,vmax=4.4e-5); plt.colorbar(im,ax=ax[0]); ax[0].set_title("liquid median (r bin x15 px@2x, z/4)")
im=ax[1].imshow(BR.T,aspect="auto",vmin=3.2e-5,vmax=4.4e-5); plt.colorbar(im,ax=ax[1]); ax[1].set_title("mask median")
z=np.arange(len(v))*4
ax[2].plot(z,np.nanmedian(B,1),label="liquid"); ax[2].plot(z,np.nanmedian(BR,1),label="mask"); ax[2].legend(); ax[2].grid()
plt.tight_layout(); plt.savefig(W+"/prof_z.png",dpi=45)
