#!/bin/bash
# big_sandstone_full2: overlaps of all neighbouring scans (find_overlap.py, bin 4)
D=/data2/19BM/2026-11-Boyer-1026094
O=/data2/19BM/2026-11-Boyer-1026094_rec/big_sandstone_full2_104_121_stitched/overlaps
P=/home/beams2/VNIKITIN/miniforge3/envs/holotomocupy/bin/python
F=/home/beams2/VNIKITIN/mosaic_modeling/modeling/find_overlap.py
export HDF5_USE_FILE_LOCKING=FALSE
mkdir -p $O; cd /tmp
for i in 0 1 2 3 4 5 6 7 8; do            # horizontal: inner -> outer
    a=$((104 + 2*i)); b=$((a + 1))
    echo "== horizontal $a $b"
    $P -I $F $D/big_sandstone_full2_$a.h5 $D/big_sandstone_full2_$b.h5 \
        --bright-ratio 0.617 1 --bin 4 --out $O/h_${a}_$b.png | grep "unbinned"
done
for i in 0 1 2 3 4 5 6 7; do              # vertical, both columns
    for c in 0 1; do
        a=$((104 + 2*i + c)); b=$((a + 2))
        br=$([ $c = 0 ] && echo "0.617 0.617" || echo "1 1")
        echo "== vertical $a $b"
        $P -I $F $D/big_sandstone_full2_$a.h5 $D/big_sandstone_full2_$b.h5 \
            --bright-ratio $br --bin 4 --search 529 0 80 20 --out $O/v_${a}_$b.png | grep "unbinned"
    done
done
echo "=== all done"
