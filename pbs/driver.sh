#!/bin/bash
# Login-node pipeline driver (instead of PBS -W depend): on this cluster finished jobs often hang in state E
# and never release their dependents. A stage is submitted once every job of the previous stage has written
# "[done]" to its log; jobs left in E after that are force-deleted. A job whose log shows no "[done]" after it
# leaves the queue stops the driver.  Usage: nohup bash pbs/driver.sh > logs/hpc/driver.log 2>&1 &
cd /ibdc-scratch2/home/IBDCHPCU0159/OmicsBridge
sub() { # queue name jobfile [extra -v vars]
  local id; id=$(qsub -q "$1" -N "$2" -v "JOB=pbs/jobs/$3${4:+,$4}" pbs/run.pbs) || exit 1
  echo "$(date +%T) submitted $2 $id" >&2; echo "${id%%.*}"; }
wait_all() { # name:id ...
  while :; do
    local pending=0
    for x in "$@"; do
      local n=${x%%:*} id=${x##*:} log
      log=$(ls logs/hpc/*.${id}.log 2>/dev/null | head -n 1)
      if [ -n "$log" ] && grep -q '^\[done\]' "$log"; then
        qstat "$id" 2>/dev/null | grep -q " E " && qdel -W force "$id" 2>/dev/null
        continue
      fi
      if ! qstat "$id" >/dev/null 2>&1 || qstat "$id" 2>/dev/null | grep -q " [EF] "; then
        sleep 30
        if ! { [ -n "$log" ] && grep -q '^\[done\]' "$log"; }; then
          if ! qstat "$id" 2>/dev/null | grep -q " [RQH] "; then echo "$(date +%T) FAILED $n ($id): see $log" >&2; exit 1; fi
        fi
      fi
      pending=1
    done
    [ $pending = 0 ] && { echo "$(date +%T) stage done: $*" >&2; return; }
    sleep 30
  done; }

a=$(sub simulationq 12_baselines 12_baselines.sh)
b=$(sub highq 11_cis_r1 11_cis_r1.sh)
c=$(sub highq 11_cis_r3 11_cis_r3.sh)
wait_all 12:$a
d=$(sub simulationq 10_base_r1 10_base_r1.sh)
wait_all 11a:$b
e=$(sub highq 10_base_r3 10_base_r3.sh)
wait_all 11b:$c
f=$(sub highq 16_arch_bench 16_arch_bench.sh)
wait_all 10a:$d 10b:$e
g=$(sub simulationq 13_select_blend 13_select_blend_ref340.sh); wait_all 13:$g
h=$(sub simulationq 14_refit_tmonet 14_refit_baselines_tmonet.sh); wait_all 14:$h
i=$(sub simulationq 15_final_eval 15_final_eval.sh); wait_all 15:$i
echo "$(date +%T) reproduction chain complete (arch bench: $f)" >&2
