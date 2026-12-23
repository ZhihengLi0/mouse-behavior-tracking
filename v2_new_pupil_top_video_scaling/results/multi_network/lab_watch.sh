#!/bin/bash
# Mac side: looks at the lab machine once a minute and ENDS (printing what happened) as soon as there is something to
# tell the user: a new ALERT of the watchdog (short pauses that end by themselves are normal and are only counted;
# a pause longer than 5 minutes is told), a job finished or failed, the queue or the watchdog no longer running,
# or the machine not reachable for 15 minutes. What was already reported is kept in watch_state.txt.
R=mitralab@${LAB_IP:-10.9.254.211}; D=$(dirname "$0"); ST=$D/watch_state.txt
[ -f $ST ] || echo "0 0" > $ST
read A0 E0 < $ST
PAT='job finished|JOB FAILED|QUEUE EMPTY|stop file found|STEP FAILED|PREDICTION FAILED'
MISS=0; DOWN=0; LONG=0
while true; do
  O=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $R "cd ~/zhiheng_mouse/tools; echo A=\$(grep ALERT watchdog.log | grep -c -v -E 'PAUSE number|RESUME'); echo P=\$(tail -1 watchdog_trace.csv | awk -F, '{print \$NF}'); echo E=\$(grep -c -E '$PAT' queue.log); echo Q=\$(pgrep -f '[b]ash lab_queue.sh' | wc -l); echo W=\$(pgrep -f '[b]ash watchdog.sh' | wc -l)" 2>/dev/null)
  if [ -z "$O" ]; then
    MISS=$((MISS+1)); [ $MISS -ge 15 ] && { echo "LAB MACHINE NOT REACHABLE for 15 minutes (the jobs go on there; the Mac may have left the Stanford network or the address changed)"; exit 0; }
    sleep 60; continue
  fi
  MISS=0; eval "$O"
  if [ "$A" -gt "$A0" ] || [ "$E" -gt "$E0" ]; then
    sleep 5
    ssh -o BatchMode=yes -o ConnectTimeout=10 $R "cd ~/zhiheng_mouse/tools; grep ALERT watchdog.log | grep -v -E 'PAUSE number|RESUME' | tail -n +$((A0+1)); echo short pauses so far: \$(grep -c 'PAUSE number' watchdog.log); grep -E '$PAT' queue.log | tail -n +$((E0+1)); echo '--- now'; tail -1 watchdog_trace.csv; grep -E '^\[.*(: x0|whole video predicted)' queue.log | tail -3"
    echo "$A $E" > $ST; exit 0
  fi
  if [ "$P" = 1 ]; then LONG=$((LONG+1)); [ $LONG -ge 5 ] && { echo "TRAINING FROZEN for more than 5 minutes because the machine is hot"; ssh -o BatchMode=yes -o ConnectTimeout=10 $R "grep ALERT ~/zhiheng_mouse/tools/watchdog.log | tail -2; tail -1 ~/zhiheng_mouse/tools/watchdog_trace.csv"; exit 0; }; else LONG=0; fi
  if [ "$Q" = 0 ] || [ "$W" = 0 ]; then
    DOWN=$((DOWN+1)); [ $DOWN -ge 3 ] && { echo "NOT RUNNING on the lab machine: queue processes $Q, watchdog processes $W"; ssh -o BatchMode=yes -o ConnectTimeout=10 $R "tail -4 ~/zhiheng_mouse/tools/queue.log; tail -2 ~/zhiheng_mouse/tools/watchdog.log"; exit 0; }
  else DOWN=0; fi
  sleep 60
done
