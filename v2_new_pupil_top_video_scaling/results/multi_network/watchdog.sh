#!/bin/bash
# Lab Linux machine: protects the machine while the queue (lab_queue.sh) runs. Reads every 5 s the GPU temperature, the
# hottest CPU core, the disk temperature, free memory and free disk.
#   PAUSE      too hot -> the queue's processes are frozen (SIGSTOP); the load on GPU and CPU drops to zero at once.
#              They go on (SIGCONT) when the machine has cooled down. Nothing is lost. Heat never kills a training.
#   EMERGENCY  memory or disk almost full -> stop file written, queue and training killed. The running training is
#              lost and starts again from scratch at the next launch; finished jobs are kept.
# CPU rule: this laptop's processor touches 100 C for milliseconds under any load and slows itself down there (seen in
# the kernel's throttle counters), so one hot reading means nothing; the rule uses the mean of the last five minutes.
# Every event is a line starting with ALERT in watchdog.log. Pop-ups on the machine's own screen only for the three
# dangerous events (emergency stop, power cable pulled, still hot after 15 min frozen); see POPUP below.
# All readings go to watchdog_trace.csv; a summary line is written every 10 minutes.
T=$HOME/zhiheng_mouse/tools; LOG=$T/watchdog.log; TRACE=$T/watchdog_trace.csv
STEP=5
GPU_PAUSE=88;  GPU_RESUME=75      # one reading is enough; the card slows itself down at 94 C and shuts down at 99 C
CPU_PAUSE=99;  CPU_RESUME=78      # mean of the hottest core over the last FIVE minutes; the processor's limit is 100 C.
CPU_WIN=60                        # readings in that mean (60 x 5 s)
                                  # 95 was tried first (2026-12-22): it froze the training every 70-90 s for 5 s, the mean
                                  # temperature stayed at 92 C and the training got about 5 % slower, so it only cost time.
                                  # User's rule: keep it running, stop only when the machine is really in danger. 98 means
                                  # the core sits at its limit for a whole minute although the processor slows itself down.
                                  # 2026-12-24, user: no pop-ups, monitoring is enough, and relax the rule. In 47 h under
                                  # the 98 rule: 311 pauses of about 5 s, every one from the CPU one-minute mean reaching
                                  # 98; GPU never above 80 C. The machine's own shutdown points are far away (ACPI 119 C,
                                  # GPU 99 C) and the processor slows itself down at 100. New rule: freeze only when the
                                  # five-minute mean is 99 or more, i.e. the core stays at its limit although it slows
                                  # itself down (cooling not working).
SSD_PAUSE=75                      # the disk's critical temperature is 81.85 C
MEM_KILL_MB=600                   # memory still available (3 readings in a row)
DISK_STOP_GB=15; DISK_KILL_GB=5   # free disk: no new job below 15 GB, emergency below 5 GB
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" >> $LOG; }
POPUP=emergency                   # none | emergency | all. emergency = pop-up only for alarm() events; everything is logged.
note(){ DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/$(id -u)/bus notify-send -u critical "Zhiheng training watchdog" "$1" 2>/dev/null; }
alert(){ say "ALERT $*"; [ "$POPUP" = all ] && note "$*"; return 0; }          # routine events: log only
alarm(){ say "ALERT $*"; [ "$POPUP" != none ] && note "$*"; return 0; }        # dangerous events: log and pop-up
gpu(){ nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits 2>/dev/null | head -1; }
cpu(){ for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = coretemp ] && cat $h/temp*_input; done 2>/dev/null | sort -n | tail -1 | awk '{printf "%d", $1/1000}'; }
ssd(){ for h in /sys/class/hwmon/hwmon*; do [ "$(cat $h/name 2>/dev/null)" = nvme ] && cat $h/temp1_input; done 2>/dev/null | head -1 | awk '{printf "%d", $1/1000}'; }
mem(){ awk '/MemAvailable/{printf "%d", $2/1024}' /proc/meminfo; }
disk(){ df -BG --output=avail / | tail -1 | tr -dc '0-9'; }
qsid(){ p=$(pgrep -o -f 'bash lab_queue.sh'); [ -n "$p" ] && ps -o sid= -p $p | tr -d ' '; }
sig(){ s=$(qsid); [ -n "$s" ] && pkill -$1 -s $s; }
emergency(){
  alarm "EMERGENCY STOP: $1. Queue and training stopped; finished jobs are kept; the running training starts again from scratch at the next launch."
  touch $T/queue.stop
  s=$(qsid)
  if [ -n "$s" ]; then pkill -CONT -s $s; pkill -KILL -f 'bash lab_queue.sh'; pkill -TERM -s $s; sleep 20; pkill -KILL -s $s; fi
  say "watchdog exits after the emergency stop"; exit 0
}
say "watchdog started: pause at GPU >= $GPU_PAUSE C, or CPU five-minute mean >= $CPU_PAUSE C, or disk >= $SSD_PAUSE C (go on at GPU <= $GPU_RESUME and CPU <= $CPU_RESUME); emergency only at memory below $MEM_KILL_MB MB or disk free below $DISK_KILL_GB GB; pop-ups: $POPUP"
[ -f $TRACE ] || echo "time,gpu_c,cpu_hottest_core_c,cpu_one_minute_mean_c,disk_c,memory_available_mb,paused" > $TRACE
PAUSED=0; PAUSE_T0=0; ACW=0; LOWMEM=0; NOGPU=0; GONE=0; LAST=0; GMAX=0; MMAX=0; M5MAX=0; CM5=0; DSTOP=0; NP=0; PSEC=0; T0=$(date +%s); STILL=0; HIST=""
while true; do
  G=$(gpu); C=$(cpu); S=$(ssd); M=$(mem); D=$(disk); NOW=$(date +%s)
  G=${G:-0}; C=${C:-0}; S=${S:-0}
  if [ -z "$(qsid)" ]; then
    GONE=$((GONE+1)); [ $GONE -ge 120 ] && { say "queue not running for 10 min: watchdog exits (highest seen: GPU $GMAX C, CPU one-minute mean $MMAX C, five-minute mean $M5MAX C; pauses $NP, $PSEC s in all)"; exit 0; }
    sleep $STEP; continue
  fi
  GONE=0
  HIST=$(echo "$HIST $C" | awk -v w=$CPU_WIN '{n=NF; s=(n>w)?n-w+1:1; for(i=s;i<=n;i++) printf "%s ", $i}')
  CM=$(echo "$HIST" | awk '{s=(NF>12)?NF-11:1; t=0; for(i=s;i<=NF;i++) t+=$i; printf "%d", t/(NF-s+1)+0.5}')      # last minute (trace column)
  CM5=$(echo "$HIST" | awk '{t=0; for(i=1;i<=NF;i++) t+=$i; printf "%d", t/NF+0.5}')                              # last five minutes (the rule)
  NH=$(echo "$HIST" | wc -w)
  echo "$(date +%H:%M:%S),$G,$C,$CM,$S,$M,$PAUSED" >> $TRACE
  [ "$G" -gt "$GMAX" ] && GMAX=$G; [ $PAUSED -eq 0 ] && [ $NH -ge 12 ] && [ "$CM" -gt "$MMAX" ] && MMAX=$CM
  [ $PAUSED -eq 0 ] && [ $NH -ge $CPU_WIN ] && [ "$CM5" -gt "$M5MAX" ] && M5MAX=$CM5
  AC=$(cat /sys/class/power_supply/AC*/online 2>/dev/null | head -1)
  if [ "$AC" = 0 ] && [ $ACW -eq 0 ]; then ACW=1; alarm "POWER CABLE not connected: the laptop runs on battery (battery $(cat /sys/class/power_supply/BAT*/capacity 2>/dev/null | head -1) %). Nothing is stopped; the training is lost if the battery runs out."; fi
  if [ "$AC" = 1 ] && [ $ACW -eq 1 ]; then ACW=0; alert "power cable connected again"; fi
  if [ "$G" = 0 ]; then NOGPU=$((NOGPU+1)); [ $NOGPU -eq 12 ] && alert "the graphics card does not answer (nvidia-smi fails) for 1 min; the training will probably fail"; else NOGPU=0; fi
  if [ "$M" -lt $MEM_KILL_MB ]; then LOWMEM=$((LOWMEM+1)); [ $LOWMEM -ge 3 ] && emergency "only $M MB of memory available"; else LOWMEM=0; fi
  [ "$D" -lt $DISK_KILL_GB ] && emergency "only $D GB of disk free"
  if [ "$D" -lt $DISK_STOP_GB ] && [ $DSTOP -eq 0 ]; then DSTOP=1; touch $T/queue.stop; alert "only $D GB of disk free: stop file written, the queue ends after the running job"; fi
  if [ $PAUSED -eq 0 ]; then
    WHY=""
    [ "$G" -ge $GPU_PAUSE ] && WHY="GPU $G C"
    [ $NH -ge $CPU_WIN ] && [ "$CM5" -ge $CPU_PAUSE ] && WHY="$WHY CPU five-minute mean $CM5 C"
    [ "$S" -ge $SSD_PAUSE ] && WHY="$WHY disk $S C"
    if [ -n "$WHY" ]; then
      sig STOP; PAUSED=1; PAUSE_T0=$NOW; NP=$((NP+1)); STILL=0
      alert "PAUSE number $NP: too hot ($WHY). Training frozen until it cools down; nothing is lost."
    fi
  else
    if [ "$G" -le $GPU_RESUME ] && [ "$C" -le $CPU_RESUME ] && [ "$S" -lt $((SSD_PAUSE-8)) ]; then
      sig CONT; PAUSED=0; PSEC=$((PSEC+NOW-PAUSE_T0)); HIST=""
      alert "RESUME: cooled down (GPU $G C, CPU $C C) after $((NOW-PAUSE_T0)) s. Training goes on. Frozen $PSEC s of the $((NOW-T0)) s watched so far."
    elif [ $(( (NOW-PAUSE_T0) / 900 )) -gt $STILL ]; then
      STILL=$(( (NOW-PAUSE_T0) / 900 ))
      alarm "STILL HOT after $((NOW-PAUSE_T0)) s frozen (GPU $G C, CPU $C C, disk $S C): the heat does not come from the training. Training stays frozen; somebody should look at the machine."
    fi
  fi
  if [ $((NOW-LAST)) -ge 600 ]; then LAST=$NOW; say "ok: GPU $G C, CPU now $C C (one-minute mean $CM C, five-minute mean $CM5 C), disk $S C, memory available $M MB, disk free $D GB, paused $PAUSED; so far highest GPU $GMAX C, highest CPU one-minute mean $MMAX C, highest five-minute mean $M5MAX C, pauses $NP ($PSEC s)"; fi
  sleep $STEP
done
