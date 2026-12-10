#!/bin/bash
# Every 5 min: if no mouse2Tiles job is queued/running and levels are ready, submit a tile job (10 nodes per ready level, max 5 levels).
J=/eagle/APS_IRI/vnikitin/mouse2_hr/jobs
while true; do
  ssh -o BatchMode=yes polaris.alcf.anl.gov "
    qstat -u \$USER 2>/dev/null | grep -q mouse2Til && { echo \"\$(date +%H:%M) job active\"; exit 0; }
    n=\$(bash $J/ready_levels.sh | wc -l)
    [ \$n -ge 1 ] || { echo \"\$(date +%H:%M) nothing ready\"; exit 0; }
    [ \$n -gt 5 ] && n=5
    echo \"\$(date +%H:%M) submit \$n levels: \$(qsub -l select=\$((n*10)):system=polaris $J/run_tiles.pbs)\""
  sleep 300
done
