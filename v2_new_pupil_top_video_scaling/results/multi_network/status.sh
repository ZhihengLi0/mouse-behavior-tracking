#!/bin/bash
# What the lab queue is doing right now.
T=$HOME/zhiheng_mouse/tools
pgrep -f lab_queue.sh >/dev/null && echo "queue: RUNNING" || echo "queue: not running"
tail -6 $T/queue.log
L=$(ls -t $T/logs/*.log 2>/dev/null | head -1)
[ -n "$L" ] && { echo "--- $(basename $L)"; grep -a -E "Epoch [0-9]+/[0-9]+" "$L" | tail -1 | cut -c1-110; M=$(ls -td $HOME/zhiheng_mouse/dlc_projects/*/dlc-models-pytorch/iteration-0/*/train 2>/dev/null | head -1); grep -a -E "Epoch [0-9]+/" $M/train.txt 2>/dev/null | sed -n '2p;$p' | cut -c1-45; }
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader
df -h / | tail -1 | awk '{print "free disk:", $4}'
echo "done list:"; cat $T/jobs.done
