#!/bin/bash
# wait for the running step-1 workers (prterun pid $1), then finish step 1 and run
# steps 2-3 on 13 GPUs (tomo3 added)
O=/data2/2BM/2026-11-Shoffstall-1022825_rec_vn/OsO4_mosaic_056_060
while kill -0 $1 2>/dev/null; do sleep 30; done
cp $O/step1.log $O/step1_workers.log
cd /home/beams2/VNIKITIN/mosaic_modeling/datasets/shoffstall_OsO4
STEPS="1 2 3" HOSTS=tomo5:4,tomo4:4,tomo2:3,tomo3:2 NGPUS=13 bash run_pipeline.sh
