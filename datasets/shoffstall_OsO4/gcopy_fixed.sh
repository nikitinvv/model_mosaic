#!/bin/bash
# copy the corrected raw scans /data2 -> /gdata over the IB bridge (gio/gcopy.py:
# O_DIRECT readers on tomodata2, writers on the GPFS bridges tomo4 + tomdet, CRC per block)
MM=/home/beams2/VNIKITIN/mosaic_modeling/modeling; E=/home/beams2/VNIKITIN/miniforge3/envs/tomocupy-mpi/bin; G=$MM/gio
SRC=$(ls /data2/2BM/2026-11-Shoffstall-1022825/test_Sample3_OsO4_VerticalMosaic_double_fov_HR_re_0{56,57,58,59,60}_fixed.h5)
DST=/gdata/dm/2BM/2026-10/2026-10-Nikitin-0/data/Shoffstall_OsO4_mosaic
cd /tmp
$E/mpirun -H tomo4:3,tomdet:3,tomodata2:8 -n 14 -x PATH=$E:$PATH $G/ib_env.sh $E/python \
    $G/gcopy.py $SRC $DST --threads 12
