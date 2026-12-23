#!/bin/bash
# usage: orchestrate_single.sh [GPU]   (on the host, in a tmux session)
# The main online experiments of the paper on a node with one GPU (first run on an A100), in
# order. A phase whose exit file ($FASTRR_EXP/exit/single-<phase>.txt) holds 0 is skipped, so the
# script resumes after an interruption.
#   sw4ck   record sw4ck l23-l25, which run 0.1-100 ms on GPUs faster than the T4 (as on the MI50)
#   noise   measurement noise and default time of every recorded kernel (measure_noise.py)
#   kept    the kernels tuned: default time 0.1-100 ms -> $FASTRR_EXP/kept.txt (app line per row)
#   grids   grid datasets of the kept kernels (grid.py), one job per application
#   pool    the ranking-model pool of this GPU from its grids (make_pool.py) -> $FASTRR_POOL
#   refs    FastRR and Batch TPE, three seeds, leaving out the kernel (LULESH, miniFE) or the
#           application (HeCBench), validated together in validation-ref.csv
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
G=${1:-0}; X=$FASTRR_EXP; st=stage2; L=$X/single/logs
mkdir -p $L $X/exit
phase() {   # phase <name> <command...>: run unless done; stop the chain on failure
  local p=$1; shift
  if [ "$(cat $X/exit/single-$p.txt 2>/dev/null)" = 0 ]; then echo "$(date -Is) $p: done before"; return; fi
  echo "$(date -Is) $p: start"; "$@"; local rc=$?
  echo $rc > $X/exit/single-$p.txt; echo "$(date -Is) $p: rc=$rc"
  [ $rc = 0 ] || exit $rc
}
# Timed jobs need the GPU to themselves: others() lists the processes of other users on it, a
# monitor appends them to $X/single/foreign.log every 30 s, and a timed job waits for a free GPU
# and is redone (grids) or listed in $X/single/contaminated.txt (refs) if one appeared meanwhile.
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
py() { PYTHONPATH=$FASTRR_PYLIB${PYTHONPATH:+:$PYTHONPATH} $FASTRR_PYTHON -u "$@"; }

record_sw4ck() {
  env "$FASTRR_VISIBLE=$G" PYTHONPATH=$FASTRR_PYLIB $FASTRR_PYTHON -u $FASTRR/scripts/record_app.py $st sw4ck --keep 23,24,25 --memsize 4 > $L/record-sw4ck.log 2>&1
}
noise() { $JOB single-noise-job $G $st measure_noise.py --stage $st --out $X/noise --gpus $G > $L/noise.log 2>&1; }
kept() {
  py - "$X/noise/noise.csv" "$X/kept.txt" > $L/kept.log 2>&1 <<'PY'
import sys, pandas as pd
d = pd.read_csv(sys.argv[1]).dropna()
t = d[d.config == 'default'].groupby(['app', 'line']).seconds.median() * 1e3
keep = t[(t >= 0.1) & (t <= 100)]
print(t.round(3).to_string())
print(f'kept {len(keep)} of {len(t)} kernels with a default time of 0.1-100 ms')
print('excluded:', ', '.join(f'{a} l{l} ({v:.3f} ms)' for (a, l), v in t.drop(keep.index).items()) or 'none')
with open(sys.argv[2], 'w') as f:
    for a, l in keep.index:
        f.write(f'{a} {l}\n')
PY
}
by_app() { awk -v a=$1 '$1 == a {print $2}' $X/kept.txt | paste -sd, -; }
apps() { awk '{print $1}' $X/kept.txt | sort -u; }
grids() {
  local fails=0
  while read -r a l; do
    local out=$X/grids/$a-$l.csv tries=0
    while [ ! -f $out ] && [ $tries -lt 3 ]; do
      wait_free; local t0=$(date +%s)
      $JOB grid-$a-$l $G $st grid.py --stage $st --kernels $a:$l > $L/grid-$a-$l.log 2>&1
      tries=$((tries+1))
      if [ -f $out ] && [ -n "$(foreign_between $t0 $(date +%s))" ]; then
        echo "$(date -Is) grid $a l$l overlapped another user's job; redoing"
        rm -f $out ${out%.csv}.meta.json
      fi
    done
    [ -f $out ] || { echo "$(date -Is) grid $a l$l failed"; fails=$((fails+1)); }
  done < $X/kept.txt
  return $fails
}
pool() { py $FASTRR/scripts/make_pool.py --grids $X/grids --out $FASTRR_POOL > $L/make_pool.log 2>&1; }
refs() {
  local fails=0
  for a in $(apps); do
    case $a in lulesh|minife) p=loko ;; *) p=loao ;; esac
    wait_free; local t0=$(date +%s)
    $JOB ref-$a $G $st run_tuner.py --stage $st --app $a --lines $(by_app $a) --pool $p \
      --methods final-wave,tpe-batch-nocls --out $X/$st/runs --validation-name validation-ref.csv \
      > $L/ref-$a.log 2>&1
    [ -n "$(foreign_between $t0 $(date +%s))" ] && echo "ref $a $t0 $(date +%s)" >> $X/single/contaminated.txt
    [ "$(cat $X/exit/ref-$a.txt)" = 0 ] || fails=$((fails+1))
  done
  return $fails
}

echo "$(date -Is) start GPU $G, pool $FASTRR_POOL"
monitor & MON=$!; trap "kill $MON 2>/dev/null" EXIT
phase sw4ck record_sw4ck
phase noise noise
phase kept kept
phase grids grids
phase pool pool
phase refs refs
echo "$(date -Is) end"
