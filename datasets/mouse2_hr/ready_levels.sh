#!/bin/bash
# Levels whose three tiles can be built now: every segment file of the tile complete (size >= frames*frame bytes, from plan.csv)
# AND the next scan in plan order has its segment 1 complete (its flats, at the start of the file, are blended in).  Levels already tiled are left out.
JOBS=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
source $JOBS/settings.sh
python3 - "$JOBS/plan.csv" "$RAW" "$OUT" "$LEVELS" "$RINGS" <<'P'
import sys,csv,glob,os
plan,raw,out,levels,rings=sys.argv[1:6]
rows=list(csv.DictReader(open(plan)))
segs={}; order=[]
for r in rows:
    k=(int(r['level']),int(r['ring'])); segs.setdefault(k,[]).append((int(r['segment']),int(r['n_angles'])))
    if k not in order: order.append(k)
FR=2368*4432*2
def seg_ok(L,r,s,n):
    fs=glob.glob(f"{raw}/mouse_brain2_hr_L{L:02d}_r{r}_s{s}_[0-9][0-9][0-9].h5")
    return any(os.path.getsize(f)>=n*FR for f in fs)
def tile_ok(k): return all(seg_ok(k[0],k[1],s,n) for s,n in segs[k])
def ready(k):
    if not tile_ok(k): return False
    i=order.index(k)
    if i+1<len(order):
        n=order[i+1]; return seg_ok(n[0],n[1],1,40)   # flats are at the start of the file: ~1 GB is enough
    return True
for L in sorted(int(x) for x in levels.split()):
    ks=[(L,int(r)) for r in rings.split()]
    if all(os.path.exists(f"{out}/tiles/L{L}_r{r}.h5") for _,r in ks): continue
    if all(ready(k) for k in ks): print(L)
P
