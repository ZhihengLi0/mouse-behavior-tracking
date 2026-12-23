#!/bin/bash
# Mac: for each line of new_jobs.txt send the video to the lab machine (4 MB/s at most), check its size, then add the job
# to the queue's list there (read again before every job). Safe to run again: what is there already is skipped.
# The address is looked up again before every attempt, and a broken transfer goes on where it stopped.
D=$(cd "$(dirname "$0")"; pwd); H=/Users/lizhiheng/Desktop/生物/v2_new_pupil_top_video_scaling; . $D/lab_ip.sh
S(){ ssh -n $SSHO mitralab@$(lab_ip) "$@"; }
while IFS= read -r J <&3; do
  [ -z "$J" ] && continue; U=${J%% *}; F=$H/$U/$U.mp4; N=$(stat -f %z "$F") || { echo "no video $U"; continue; }
  OK=0
  for k in $(seq 1 30); do
    [ "$(S "stat -c %s zhiheng_mouse/v2_new_pupil_top_video_scaling/$U/$U.mp4 2>/dev/null")" = "$N" ] && { OK=1; break; }
    rsync -a --partial --bwlimit=4000 -e "ssh $SSHO" "$F" mitralab@$(lab_ip):zhiheng_mouse/v2_new_pupil_top_video_scaling/$U/ < /dev/null || { echo "$(date +%H:%M) attempt $k broke off: $U"; sleep 30; }
  done
  [ $OK = 1 ] || { echo "$(date +%H:%M) NOT SENT, stopping: $U"; exit 1; }
  S "cd zhiheng_mouse/tools; grep -q -x -F '$J' jobs.txt || echo '$J' >> jobs.txt" && echo "$(date +%H:%M) sent and queued: $J"
done 3< $D/new_jobs.txt
echo "$(date +%H:%M) ALL SENT"; S "cat zhiheng_mouse/tools/jobs.txt; df -h / | tail -1"
