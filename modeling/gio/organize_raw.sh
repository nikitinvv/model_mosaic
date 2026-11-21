#!/bin/bash
# after full2_tomobank.sh: raw scans of both series into raw/, raw_bin2x2/, raw_bin4x4/
T=/gdata/dm/19BM/2026-11/2026-11-Boyer-1026094/analysis/tomobank
L=/home/beams2/VNIKITIN/mosaic_modeling/modeling/gio/logs/full2_tomobank.log
until grep -q -E "all done|FAILED" $L; do sleep 60; done
grep -q "all done" $L || { echo "=== organize skipped (chain failed)  $(date)" >> $L; exit 1; }
cd $T && mkdir -p raw raw_bin2x2 raw_bin4x4 && chmod a+rwx raw raw_bin2x2 raw_bin4x4
mv big_sandstone_full*_bin2x2.h5 raw_bin2x2/
mv big_sandstone_full*_bin4x4.h5 raw_bin4x4/
mv big_sandstone_full*.h5 big_sandstone_full*.config raw/
echo "=== organized: raw $(ls raw | grep -c h5$) h5 + $(ls raw | grep -c config$) config, raw_bin2x2 $(ls raw_bin2x2 | wc -l), raw_bin4x4 $(ls raw_bin4x4 | wc -l)  $(date)" >> $L
