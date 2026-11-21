#!/bin/bash
# wait for the two L6 tiles, then stitch -> Paganin -> FBP on all machines
until grep -q done /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/run_L6_r1.out && grep -q done /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/run_L6_r2.out; do
    if grep -q FAILED /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/run_L6_r1.out /gdata/dm/19BM/2026-11/2026-11-Nikitin-1026094/analysis/marmoset_hr/logs/run_L6_r2.out; then echo "tile FAILED"; exit 1; fi
    sleep 30
done
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/marmoset_hr
HOSTS=tomo4:8,tomo2:3,tomo5:4 NP=15 NZ_GPU=1 bash run_L6_pipeline.sh
