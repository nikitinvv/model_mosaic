"""Container crop of the binned marmoset volume: keep slices [Z0, Z1) (drops
the container floor), 0 outside the wall's inner surface (circle fitted per
height), and crop x/y to the interior.  Liquid and sample are kept."""
import glob, os, numpy as np, tifffile, matplotlib
from concurrent.futures import ThreadPoolExecutor
matplotlib.use("Agg"); import matplotlib.pyplot as plt
W="/home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset/brainmask"
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
SRC, OUT = M+"/rec_bin8x8", M+"/rec_bin8x8_crop"
WALL, Z0, Z1 = 75, 0, 1752
fit=np.load(W+"/wall_outer.npy")
fs=sorted(glob.glob(SRC+"/rec_*.tiff")); zz=np.arange(len(fs))
g=(fit[:,0]>100)&(fit[:,0]<1780)
cx,cy,Ro=[np.polyval(np.polyfit(fit[g,0],fit[g,i],2),zz) for i in (1,2,3)]
Rc=Ro-WALL
sl=slice(Z0,Z1)
x0=int(np.floor((cx-Rc)[sl].min()))-2; x1=int(np.ceil((cx+Rc)[sl].max()))+2
y0=int(np.floor((cy-Rc)[sl].min()))-2; y1=int(np.ceil((cy+Rc)[sl].max()))+2
x1+= (x1-x0)%2; y1+=(y1-y0)%2
print(f"slices [{Z0},{Z1}) -> {Z1-Z0}; x [{x0},{x1}) y [{y0},{y1}) -> {y1-y0} x {x1-x0}; cut radius {Rc[sl].min():.0f}..{Rc[sl].max():.0f}")
yy,xx=np.mgrid[y0:y1,x0:x1].astype(np.float32)
os.makedirs(OUT,exist_ok=True)
def one(z):
    a=tifffile.imread(fs[z])[y0:y1,x0:x1]; keep=(yy-cy[z])**2+(xx-cx[z])**2<Rc[z]**2
    tifffile.imwrite(f"{OUT}/rec_{z-Z0:05d}.tiff", np.where(keep,a,0).astype(np.float32))
list(ThreadPoolExecutor(32).map(one,range(Z0,Z1)))
with open(OUT+"/README.txt","w") as f:
    f.write(f"from rec_bin8x8 (8x8x8 binned rec.h5): slices [{Z0},{Z1}), y [{y0},{y1}), x [{x0},{x1}); "
            f"0 outside the container wall (circle fit per slice, radius {Rc[sl].min():.0f}-{Rc[sl].max():.0f} px). "
            f"rec_00000 = rec_bin8x8 slice {Z0}.\n")
lo,hi=-6e-6,5.1e-5
rd=lambda z: tifffile.imread(f"{OUT}/rec_{z:05d}.tiff")
ks=[30,169,846,1410,1700,1751]
fig,ax=plt.subplots(2,4,figsize=(28,14))
for a,k in zip(ax.flat,ks): a.imshow(rd(k),cmap="gray",vmin=lo,vmax=hi); a.set_title(f"slice {k}")
n=Z1-Z0; ny=y1-y0; nx=x1-x0
ax.flat[6].imshow(np.stack([rd(z)[ny//2] for z in range(0,n,2)]),cmap="gray",vmin=lo,vmax=hi,aspect=2); ax.flat[6].set_title("XZ")
ax.flat[7].imshow(np.stack([rd(z)[:,nx//2] for z in range(0,n,2)]),cmap="gray",vmin=lo,vmax=hi,aspect=2); ax.flat[7].set_title("YZ")
plt.tight_layout(); plt.savefig(W+"/crop.png",dpi=35)
print("wrote", n, "slices to", OUT)
