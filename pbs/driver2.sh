#!/bin/bash
# Stage driver after the RidgeCis-v2 removal: waits for 14 (refit/baselines/TMO-Net) and 20 (GNN), then runs
# 15 (final evaluation, CPTAC, embeddings, MOGONET) and 17 (benchmark table + figures). See pbs/driver.sh notes.
cd /ibdc-scratch2/home/IBDCHPCU0159/OmicsBridge
done_log() { local l; l=$(ls logs/hpc/*.$1.log 2>/dev/null | head -n 1); [ -n "$l" ] && grep -q '^\[done\]' "$l"; }
wait_id() { while ! done_log $1; do
    if ! qstat $1 2>/dev/null | grep -q " [RQHE] "; then sleep 60; done_log $1 || { echo "$(date +%T) FAILED $1" >&2; exit 1; }; fi
    sleep 30; done; echo "$(date +%T) done $1" >&2; }
sub() { local id; id=$(qsub -q "$1" -N "$2" -v "JOB=pbs/jobs/$3" pbs/run.pbs) || exit 1; echo "$(date +%T) submitted $2 $id" >&2; echo "${id%%.*}"; }
wait_id 315488
a=$(sub simulationq 15_final_eval 15_final_eval.sh); wait_id $a
wait_id 315489
b=$(sub simulationq 17_benchmark_plots 17_benchmark_plots.sh); wait_id $b
echo "$(date +%T) ALL DONE" >&2
