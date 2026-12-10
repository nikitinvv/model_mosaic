import h5py, numpy as np, sys
from PIL import Image
D="/gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/data/mouse_brain2_hr_L%02d_r%d_s1_001.h5"
dark=np.mean(h5py.File(D%(1,3),"r")["exchange/data_dark"][:],0).astype(np.float32)
def proj(L,r,i=0):
    f=h5py.File(D%(L,r),"r"); I=f["exchange/data"][i].astype(np.float32)
    F=np.mean(f["exchange/data_white"][:],0).astype(np.float32)
    return (I-dark)/np.maximum(F-dark,1)
levels=[1,2,3]; P=[proj(L,1) for L in levels]; H,W=P[0].shape; ov=342
# which orientation matches: A bottom rows vs B top rows, or A top vs B bottom
a,b=P[0],P[1]
c1=np.corrcoef(a[-ov:,500:3500].ravel(),b[:ov,500:3500].ravel())[0,1]
c2=np.corrcoef(a[:ov,500:3500].ravel(),b[-ov:,500:3500].ravel())[0,1]
print("corr A-bottom/B-top %.3f   A-top/B-bottom %.3f"%(c1,c2))
rows=[P[0]]; 
down = c1>=c2    # next level lies below in image
out=P[0]
for q in P[1:]:
    w=np.linspace(0,1,ov,dtype=np.float32)[:,None]
    if down:
        blend=out[-ov:]*(1-w)+q[:ov]*w; out=np.vstack([out[:-ov],blend,q[ov:]])
    else:
        blend=q[-ov:]*(1-w)+out[:ov]*w; out=np.vstack([q[:-ov],blend,out[ov:]])
print(out.shape,"down" if down else "up")
if not down: out=out[::-1]  # show L1 at top consistently? keep next-level-above
lo,hi=np.percentile(out,[0.5,99.5]); img=np.clip((out-lo)/(hi-lo),0,1)
im=(img.reshape(img.shape[0]//2,2,img.shape[1]//2,2).mean((1,3))*255).astype(np.uint8)
Image.fromarray(im).save("/data2/stitch_v_L123.png"); print(im.shape)
