import glob, numpy as np, tifffile
from concurrent.futures import ThreadPoolExecutor
M="/data2/19BM/2026-11-Boyer-1026094_rec/Marmoset_test_1612mm_vertical_full_180_186_stitched/model_big1x"
fs=sorted(glob.glob(M+"/rec_bin8x8_nocontainer/rec_*.tiff"))
yy,xx=np.mgrid[:1536,:1536]; r=np.hypot(yy-770,xx-760)
ring=(r>450)&(r<600); cen=r<450
def f(z):
    a=tifffile.imread(fs[z]); return np.median(a[ring]), np.median(a[cen]), (a[ring]<1.5e-5).mean()
out=np.array(list(ThreadPoolExecutor(32).map(f,range(len(fs)))))
for z in list(range(0,140,6))+list(range(1700,1881,6)):
    print(z, "ring %.2f cen %.2f airfrac %.2f"%(out[z,0]*1e5,out[z,1]*1e5,out[z,2]))
