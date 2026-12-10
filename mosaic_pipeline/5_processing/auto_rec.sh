#!/bin/bash
# Every 5 min: resubmit run_rec.pbs (each run is 1 h; finished steps are skipped) until rec.done exists.
J=/eagle/APS_IRI/vnikitin/mouse2_hr/jobs; R=/eagle/APS_IRI/vnikitin/mouse2_hr/rec_L1_L16
while true; do
  out=$(ssh -o BatchMode=yes polaris.alcf.anl.gov "
    [ -f $R/rec.done ] && { echo \"\$(date +%H:%M) rec.done: finished\"; exit 7; }
    qstat -u \$USER 2>/dev/null | grep -q mouse2Rec && { echo \"\$(date +%H:%M) job active\"; exit 0; }
    echo \"\$(date +%H:%M) submit: \$(qsub $J/run_rec.pbs)\"")
  rc=$?
  echo "$out"
  [ $rc = 7 ] && break
  sleep 300
done
