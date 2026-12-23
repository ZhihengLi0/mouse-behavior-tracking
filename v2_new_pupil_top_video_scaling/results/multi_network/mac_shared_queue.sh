#!/bin/bash
# Mac, 2026-12-22: HRNet-W32 on the shared labels (approach 2) for videos 0 to 5, one job at a time. Same steps as the
# lab machine's lab_queue.sh: train 120 epochs -> score on test50 -> predict the whole video with the final snapshot.
#   stop after the running job: touch mac_shared.stop      log: mac_shared.log      finished: mac_shared.done
# On battery below 30 % the running job is frozen until the charger is connected; nothing is lost.
T=/Users/lizhiheng/.claude/projects/-Users-lizhiheng/tools; L=$T/lab_machine_1222
H=/Users/lizhiheng/Desktop/生物/v2_new_pupil_top_video_scaling; P=$H/../dlc_projects/EyePupilEllipse-Zhiheng-2026-09-20
PY=/Users/lizhiheng/miniforge3/envs/DEEPLABCUT/bin/python; LOGF=$T/mac_shared.log; DONE=$T/mac_shared.done; TAG=hrnet_w32_shared
export PYTORCH_ENABLE_MPS_FALLBACK=1; touch $DONE
say(){ echo "[$(date '+%m-%d %H:%M')] $*" >> $LOGF; }
guarded(){ # run a command, freeze it while the battery is low
  "$@" & local c=$! f=0 b
  while kill -0 $c 2>/dev/null; do
    b=$(pmset -g batt); n=$(echo "$b" | grep -o '[0-9]*%' | tr -d %)
    if echo "$b" | grep -q "AC Power"; then [ $f = 1 ] && { kill -CONT $c; f=0; say "charger connected: job goes on"; }
    elif [ "${n:-100}" -lt 30 ] && [ $f = 0 ]; then kill -STOP $c; f=1; say "battery $n %: job frozen until the charger is connected"; fi
    sleep 20
  done; wait $c; }
canread(){ ls $H/scripts/scale_step.py $P/config.yaml >/dev/null 2>&1; }
waitdesk(){ # 22 Dec: macOS took the Desktop permission away for a while and five jobs failed; wait instead
  canread && return; say "Desktop folder not readable: queue waits"; until canread; do sleep 30; done; say "Desktop folder readable again: queue goes on"; }
say "=== Mac queue launch"
while read -r UNIT STEP SHUF <&3; do
  [ -z "$UNIT" ] && continue; V=${UNIT%%_*}; ID=${V}_step${STEP}_$TAG; LOG=$T/mac_shared_$ID.log
  grep -q "$ID" $DONE && continue
  [ -f $T/mac_shared.stop ] && { say "=== stop file found: queue stops"; exit 0; }
  [ $(df -g / | tail -1 | awk '{print $4}') -lt 50 ] && { say "=== less than 50 GB of disk free: queue stops"; exit 0; }
  waitdesk
  PRIOR=""; [ -f $L/priorS$V.txt ] && PRIOR=$(cat $L/priorS$V.txt)
  ls -d $P/dlc-models-pytorch/iteration-0/*shuffle$SHUF >/dev/null 2>&1 && { say "$ID: shuffle $SHUF exists already, skipped"; echo "SKIPPED $ID" >> $DONE; continue; }
  cd $H/scripts || exit 1
  say "=== $ID: training, shuffle $SHUF, carried in: ${PRIOR:-none}"
  guarded $PY scale_step.py --unit $UNIT --step $STEP --shuffle $SHUF ${PRIOR:+--prior $PRIOR} --net-type hrnet_w32 --tag $TAG --label-root labels --device mps >> $LOG 2>&1 < /dev/null \
    || { say "$ID: FAILED (training or scoring)"; echo "FAILED $ID" >> $DONE; continue; }
  say "$ID: $(grep -a "EVAL .*_final_$TAG:" $LOG | tail -1 | sed 's/^.*EVAL //')"
  TSI=$(grep -a -o 'TSI=[0-9]*' $LOG | tail -1 | cut -d= -f2); FIN=$(grep -a -o 'FINAL_INDEX=[0-9]*' $LOG | tail -1 | cut -d= -f2)
  waitdesk
  DEST=$H/$UNIT/training-data/predictions_${TAG}_step$(printf %02d $STEP); mkdir -p $DEST
  TMPD=$T/mac_shared_pred/$ID; mkdir -p $TMPD; cd $TMPD || exit 1
  say "$ID: predicting the whole video"
  guarded $PY -c "import deeplabcut; deeplabcut.analyze_videos(r'$P/config.yaml', [r'$H/$UNIT/$UNIT.mp4'], shuffle=$SHUF, trainingsetindex=$TSI, snapshot_index=$FIN, device='mps', batch_size=32, destfolder=r'$TMPD')" >> $LOG 2>&1 < /dev/null
  waitdesk; cp -n $TMPD/* $DEST/
  ls $DEST/*shuffle${SHUF}*snapshot*120*.h5 >/dev/null 2>&1 && { say "$ID: done"; echo "$ID" >> $DONE; } || { say "$ID: WHOLE-VIDEO PREDICTION FAILED (model kept)"; echo "FAILED $ID" >> $DONE; }
done 3<<'JOBS'
0_first5minvedio 3 40113
1_20251031_Pluto_spont_1 1 40211
2_20251031_Pluto_spont_3 1 40321
3_20251031_Pluto_spont_2 1 40411
4_20251030_Pluto_spont_1 2 40532
5_20251029_Pluto_spont_1 1 40631
JOBS
say "=== MAC QUEUE EMPTY"
