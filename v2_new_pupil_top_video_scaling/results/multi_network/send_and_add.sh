#!/bin/bash
# Mac: for each line of new_jobs.txt send the video to the lab machine, check its size, then add the job to the queue's
# list there (the queue reads the list again before every job). Safe to run again: what is there already is skipped.
R=mitralab@${LAB_IP:-10.9.254.211}; D=$(cd "$(dirname "$0")"; pwd); H=/Users/lizhiheng/Desktop/生物/v2_new_pupil_top_video_scaling
SSH="ssh -n -o BatchMode=yes -o ConnectTimeout=10"
while IFS= read -r J <&3; do
  [ -z "$J" ] && continue; U=${J%% *}; F=$H/$U/$U.mp4; N=$(stat -f %z "$F") || { echo "no video $U"; continue; }
  OK=0
  for k in 1 2 3; do
    [ "$($SSH $R "stat -c %s zhiheng_mouse/v2_new_pupil_top_video_scaling/$U/$U.mp4 2>/dev/null")" = "$N" ] && { OK=1; break; }
    rsync -a "$F" $R:zhiheng_mouse/v2_new_pupil_top_video_scaling/$U/ < /dev/null; sleep 5
  done
  [ $OK = 1 ] || [ "$($SSH $R "stat -c %s zhiheng_mouse/v2_new_pupil_top_video_scaling/$U/$U.mp4 2>/dev/null")" = "$N" ] || { echo "$(date +%H:%M) NOT SENT, stopping: $U"; exit 1; }
  $SSH $R "cd zhiheng_mouse/tools; grep -q -x -F '$J' jobs.txt || echo '$J' >> jobs.txt" && echo "$(date +%H:%M) sent and queued: $J"
done 3< $D/new_jobs.txt
echo "$(date +%H:%M) ALL SENT"; $SSH $R "cat zhiheng_mouse/tools/jobs.txt; df -h / | tail -1"
