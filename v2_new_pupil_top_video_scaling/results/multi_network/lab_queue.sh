#!/bin/bash
# Lab Linux machine (2026-12-22): one HRNet-W32 step per job, one job at a time, in the background.
#   job line:  UNIT STEP SHUFFLE LABEL_ROOT TAG PRIOR_FILE
#     LABEL_ROOT labels_hrnet_w32 = the frames HRNet picked itself (its own active learning)
#     LABEL_ROOT labels           = the frames of the ResNet-50 active learning (shared labels), TAG hrnet_w32_shared
# A job = train 120 epochs (scale_step.py, the same recipe as on the Mac, --device cuda) -> score on test50 -> predict the
# whole video with the final snapshot. The next batch is picked on the Mac afterwards (select_frames.py), not here.
# Stops before the next job when the file queue.stop exists. A failed job is written to jobs.done as FAILED and the
# queue goes on. Finished phases are skipped on a relaunch (state files), an interrupted training starts again from
# scratch after its folder is moved aside (nothing is deleted).
T=$HOME/zhiheng_mouse/tools
H=$HOME/zhiheng_mouse/v2_new_pupil_top_video_scaling
P=$HOME/zhiheng_mouse/dlc_projects/EyePupilEllipse-Zhiheng-2026-09-20
PY=/home/mitralab/Tools/Anaconda/anaconda3/envs/dlc301_zhiheng/bin/python
JOBS=$T/jobs.txt; DONE=$T/jobs.done; LOGF=$T/queue.log
mkdir -p $T/logs $T/state; touch $DONE
say(){ echo "[$(date '+%m-%d %H:%M')] $*" >> $LOGF; }
gpu(){ nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader 2>/dev/null | tr -d '\n'; }
run_job(){
  UNIT=$1; STEP=$2; SHUF=$3; ROOT=$4; TAG=$5; PRIOR=$(cat $T/$6)
  ID=${UNIT%%_*}_step${STEP}_${TAG}; LOG=$T/logs/$ID.log; VIDEO=$H/$UNIT/$UNIT.mp4
  [ -n "$PRIOR" ] && [ -f "$VIDEO" ] || { say "$ID: prior list or video not found"; return 1; }
  cd $H/scripts || return 1
  if [ ! -f $T/state/$ID.trained ]; then
    for d in $P/dlc-models-pytorch/iteration-0/*shuffle$SHUF; do
      [ -d "$d" ] && { mv "$d" "$d.interrupted_$(date +%m%d_%H%M)"; say "$ID: an unfinished model folder was moved aside"; }
    done
    say "=== $ID: training, shuffle $SHUF, label root $ROOT (gpu $(gpu))"
    $PY scale_step.py --unit "$UNIT" --step $STEP --shuffle $SHUF --prior $PRIOR --net-type hrnet_w32 --tag $TAG --label-root $ROOT --device cuda >> "$LOG" 2>&1 \
      || { say "$ID: STEP FAILED (training or scoring)"; return 1; }
    touch $T/state/$ID.trained
    say "$ID: $(grep -a "EVAL .*_final_$TAG:" "$LOG" | tail -1 | sed 's/^.*EVAL //')"
  fi
  TSI=$(grep -a -o 'TSI=[0-9]*' "$LOG" | tail -1 | cut -d= -f2); FIN=$(grep -a -o 'FINAL_INDEX=[0-9]*' "$LOG" | tail -1 | cut -d= -f2)
  [ -n "$TSI" ] && [ -n "$FIN" ] || { say "$ID: no TSI / FINAL_INDEX in the log"; return 1; }
  DEST="$H/$UNIT/training-data/predictions_${TAG}_step$(printf %02d $STEP)"; mkdir -p "$DEST"
  if [ ! -f $T/state/$ID.predicted ]; then
    say "$ID: predicting the whole video with the final snapshot (index $FIN, tsi $TSI)"
    OK=0
    for BS in 16 4; do
      $PY - >> "$LOG" 2>&1 <<PYEOF && { OK=1; break; }
import deeplabcut
deeplabcut.analyze_videos(r"$P/config.yaml", [r"$VIDEO"], shuffle=$SHUF, trainingsetindex=$TSI, snapshot_index=$FIN,
    device="cuda", batch_size=$BS, destfolder=r"$DEST")
PYEOF
      say "$ID: prediction with batch $BS failed, trying a smaller batch"
    done
    H5=$(ls "$DEST"/*shuffle${SHUF}*snapshot*120*.h5 2>/dev/null | tail -1)
    [ $OK -eq 1 ] && [ -n "$H5" ] || { say "$ID: WHOLE-VIDEO PREDICTION FAILED (the trained model is kept)"; return 1; }
    touch $T/state/$ID.predicted
    say "$ID: whole video predicted: $(basename "$H5")"
  fi
  return 0
}
say "=== queue launch; jobs: $(grep -c . $JOBS); free disk $(df -h / | tail -1 | awk '{print $4}')"
while true; do
  [ -f $T/queue.stop ] && { say "=== stop file found: queue stops here ==="; exit 0; }
  JOB=""
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    grep -q -x -F "$line" $DONE || grep -q -x -F "FAILED $line" $DONE || { JOB="$line"; break; }
  done < $JOBS
  [ -z "$JOB" ] && { say "=== QUEUE EMPTY: all jobs of the list done ==="; exit 0; }
  say "--- job: $JOB"
  if run_job $JOB; then echo "$JOB" >> $DONE; say "--- job finished: $JOB"; else echo "FAILED $JOB" >> $DONE; say "--- JOB FAILED, queue goes on: $JOB"; fi
done
