#!/bin/bash
# usage: orchestrate_single_reruns.sh [GPU]   (on the host, in a tmux session)
# The remaining online experiments of the paper on a node with one GPU, after orchestrate_single.sh
# (it waits for that script's refs phase). Phases resume from $FASTRR_EXP/exit/rerun-<phase>.txt.
#   summary    FastRR and Batch TPE on the tuning-time-table kernels that are not kept (validation-ref)
#   batch      MF screening and TPE with 60 full evaluations on the five kernels (tab:batch)
#   promote    FastRR with promotions instead of batch confirmation on the five kernels
#   bo230      BO over replays, 30 + 200 time-only evaluations, on the five kernels (tab:summary)
#   search     BO, TPE, and random search with 60 full evaluations on the kept LULESH kernels
#   ablation   FastRR without wave-aligned team counts and without refinement on the kept
#              HeCBench kernels with headroom (grid optimum above 1.05x)
#   incremental  the online store of screens, three random orders of the kept applications
#   inputs     second inputs: record, retune with FastRR, validate the first input's configurations
#   energy     the energy study (orchestrate_energy24.sh) on this GPU
# The five kernels are those of the T4 paper, kept whatever their time on this GPU.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
G=${1:-0}; X=$FASTRR_EXP; st=stage2; L=$X/reruns/logs
FIVE_L=649,844,1201; FIVE_M=290,521
mkdir -p $L $X/exit $X/single
phase() {
  local _phase=$1; shift
  if [ "$(cat $X/exit/rerun-$_phase.txt 2>/dev/null)" = 0 ]; then echo "$(date -Is) $_phase: done before"; return; fi
  echo "$(date -Is) $_phase: start"; "$@"; local rc=$?
  echo $rc > $X/exit/rerun-$_phase.txt; echo "$(date -Is) $_phase: rc=$rc"
}
others() {
  nvidia-smi -i $G --query-compute-apps=pid --format=csv,noheader 2>/dev/null | while read -r p; do
    [ -n "$p" ] && [ "$(ps -o user= -p $p 2>/dev/null)" != "$USER" ] && echo $p; done | paste -sd, -
}
monitor() { while :; do o=$(others); [ -n "$o" ] && echo "$(date +%s) $o" >> $X/single/foreign.log; sleep 30; done; }
wait_free() {
  local said=
  while [ -n "$(others)" ]; do
    [ -z "$said" ] && echo "$(date -Is) waiting for a free GPU (pids $(others))" && said=1; sleep 120
  done
}
foreign_between() { awk -v a=$1 -v b=$2 '$1 >= a && $1 <= b' $X/single/foreign.log 2>/dev/null | head -1; }
# job <tag> <script> <args...>: a timed job on the free GPU; overlap with another user's job is
# listed in $X/single/contaminated.txt for a rerun.
job() {
  local tag=$1; shift
  wait_free; local t0=$(date +%s)
  $JOB $tag $G $st "$@" > $L/$tag.log 2>&1 < /dev/null
  [ -n "$(foreign_between $t0 $(date +%s))" ] && echo "rerun $tag $t0 $(date +%s)" >> $X/single/contaminated.txt
  [ "$(cat $X/exit/$tag.txt 2>/dev/null)" = 0 ]
}
tune() {  # tag out app lines pool methods [extra args]
  local tag=$1 out=$2 app=$3 lines=$4 pool=$5 m=$6; shift 6
  job $tag run_tuner.py --stage $st --app $app --lines $lines --pool $pool --methods $m --out $X/reruns/$out "$@"
}
kept_lines() { awk -v a=$1 '$1 == a {print $2}' $X/kept.txt | paste -sd, -; }
not_kept() {  # not_kept <app> <lines>: the lines that are not in kept.txt
  for l in ${2//,/ }; do grep -qx "$1 $l" $X/kept.txt || echo $l; done | paste -sd, -
}
fails=0; ok() { "$@" || fails=$((fails+1)); }

summary() {
  fails=0
  local nl=$(not_kept lulesh $FIVE_L) nm=$(not_kept minife $FIVE_M)
  [ -n "$nl" ] && ok job ref-five-lulesh run_tuner.py --stage $st --app lulesh --lines $nl --pool loko \
      --methods final-wave,tpe-batch-nocls --out $X/$st/runs --validation-name validation-ref.csv
  [ -n "$nm" ] && ok job ref-five-minife run_tuner.py --stage $st --app minife --lines $nm --pool loko \
      --methods final-wave,tpe-batch-nocls --out $X/$st/runs --validation-name validation-ref.csv
  return $fails
}
batch() { fails=0; ok tune batch-lulesh batch lulesh $FIVE_L loko tpe-mf,tpe-60
          ok tune batch-minife batch minife $FIVE_M loko tpe-mf,tpe-60; return $fails; }
promote() { fails=0; ok tune promote-lulesh promote lulesh $FIVE_L loko final-wave-promote
            ok tune promote-minife promote minife $FIVE_M loko final-wave-promote; return $fails; }
bo230() {
  fails=0
  ok job bo230-lulesh energy_search.py --app lulesh --lines $FIVE_L --registry $X/$st/kernels/lulesh.json \
      --methods bo-speedup --out $X/reruns/bo230 --no-cache
  ok job bo230-minife energy_search.py --app minife --lines $FIVE_M --registry $X/$st/kernels/minife.json \
      --methods bo-speedup --out $X/reruns/bo230 --no-cache
  return $fails
}
search() { fails=0; ok tune search-lulesh search lulesh $(kept_lines lulesh) loko bo-60,tpe-60,random-60 --cache
           return $fails; }
ablation() {
  fails=0
  local hec
  hec=$($FASTRR_PYTHON - "$X" <<'PY'
import json, sys, glob, collections
X = sys.argv[1]
kept = [r.split() for r in open(f'{X}/kept.txt').read().splitlines() if r.strip()]
by = collections.defaultdict(list)
for app, line in kept:
    if app in ('lulesh', 'minife'):
        continue
    try:
        import pandas as pd
        best = pd.read_csv(f'{X}/grids/{app}-{line}.csv').speedup.max()
    except FileNotFoundError:
        continue
    if best > 1.05:
        by[app].append(line)
print(' '.join(f'{a}:{",".join(ls)}' for a, ls in sorted(by.items())))
PY
)
  echo "ablation kernels: $hec"
  for al in $hec; do ok tune abl-${al%%:*} ablation ${al%%:*} ${al##*:} loao final,final-wave-norefine; done
  return $fails
}
incremental() {
  fails=0
  local apps=$(awk '{print $1}' $X/kept.txt | sort -u | paste -sd' ' -)
  for lane in 0 1 2; do
    local order=$($FASTRR_PYTHON -c "import random; a='$apps'.split(); random.Random($lane).shuffle(a); print(','.join(a))")
    grep -q "^lane $lane:" $X/reruns/orders.txt 2>/dev/null || echo "lane $lane: $order" >> $X/reruns/orders.txt
    ok job inc-lane$lane inc_run.py --lane $lane --order $order --kept $X/kept.txt
  done
  return $fails
}
inputs() {
  fails=0
  for ab in minife:minife-150:290,521 s3d:s3d-s3:159,165,171,183,220,226 su3:su3-l24:41 \
            simplemoc:simplemoc-s1500k:379 minisweep:minisweep-c884:282,315,348,383 \
            miniWeather:miniWeather-1600:760; do
    IFS=: read a b lines <<< "$ab"
    lines=$(for l in ${lines//,/ }; do grep -qx "$a $l" $X/kept.txt && echo $l; done | paste -sd, -)
    [ -n "$lines" ] || { echo "inputs $b: no kept kernel"; continue; }
    bash $FASTRR/scripts/record_all_inputs.sh $b $G >> $L/inputs-record.log 2>&1
    ok tune inputs-retune-$b inputs/runs $b $lines loao final-wave --validate-rounds 0
    ok job inputs-validate-$b validate_inputs.py --app-a $a --app-b $b --lines $lines
  done
  return $fails
}
energy() {
  wait_free; local t0=$(date +%s)
  FASTRR_ENERGY_GPUS=$G bash $FASTRR/scripts/orchestrate_energy24.sh > $L/energy24.log 2>&1 < /dev/null
  local rc=$?
  [ -n "$(foreign_between $t0 $(date +%s))" ] && echo "rerun energy $t0 $(date +%s)" >> $X/single/contaminated.txt
  return $rc
}

echo "$(date -Is) start GPU $G; waiting for orchestrate_single.sh refs"
until [ "$(cat $X/exit/single-refs.txt 2>/dev/null)" = 0 ]; do sleep 300; done
monitor & MON=$!; trap "kill $MON 2>/dev/null" EXIT
for p in summary batch promote bo230 search ablation incremental inputs energy; do phase $p $p; done
echo "$(date -Is) end"
