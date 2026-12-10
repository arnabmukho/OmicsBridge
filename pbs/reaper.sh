#!/bin/bash
# Force-delete own PBS jobs stuck in state E whose log already shows "[done]" (they hold GPU slots).
cd /ibdc-scratch2/home/IBDCHPCU0159/OmicsBridge
while :; do
  for id in $(qstat -u $USER 2>/dev/null | awk '$10=="E"{print $1}' | cut -d. -f1); do
    log=$(ls logs/hpc/*.${id}.log 2>/dev/null | head -n 1)
    [ -n "$log" ] && grep -q '^\[done\]' "$log" && { qdel -W force "$id" 2>/dev/null; echo "$(date +%T) reaped $id"; }
  done
  sleep 60
done
