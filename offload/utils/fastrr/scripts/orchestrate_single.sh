#!/bin/bash
# usage: orchestrate_single.sh [GPU]   (on the host, in a tmux session)
# The main online experiments of the paper on a node with one GPU (first run on an A100), in
# order. A phase whose exit file ($FASTRR_EXP/exit/single-<phase>.txt) holds 0 is skipped, so the
# script resumes after an interruption.
#   record  every kernel of the 12 applications (record_app.py --keep all), not only the T4's
#   noise   measurement noise and default time of every recorded kernel (measure_noise.py)
#   kept    the kernels tuned: a loop trip count and a default time of 0.1-100 ms on this GPU
#           -> $FASTRR_EXP/kept.txt; grid.txt adds the five kernels of the paper's tuning-time
#           tables (SUMMARY), which are kept whatever their time
#   grids   grid datasets of the kernels of grid.txt (grid.py)
#   pool    the ranking-model pool of this GPU from its grids (make_pool.py) -> $FASTRR_POOL
#   refs    FastRR and Batch TPE on the kept kernels, three seeds, leaving out the kernel
#           (LULESH, miniFE) or the application (HeCBench), validated in validation-ref.csv
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
G=${1:-0}; X=$FASTRR_EXP; st=stage2; L=$X/single/logs
APPS="xsbench rsbench simplemoc su3 haccmk amgmk minisweep miniWeather sw4ck s3d minife lulesh"
SUMMARY="lulesh 649|lulesh 844|lulesh 1201|minife 290|minife 521"
mkdir -p $L $X/exit
phase() {   # phase <name> <command...>: run unless done; stop the chain on failure
  local _phase=$1; shift
  if [ "$(cat $X/exit/single-$_phase.txt 2>/dev/null)" = 0 ]; then echo "$(date -Is) $_phase: done before"; return; fi
  echo "$(date -Is) $_phase: start"; "$@"; local rc=$?
  echo $rc > $X/exit/single-$_phase.txt; echo "$(date -Is) $_phase: rc=$rc"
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

record() {
  local fails=0 m
  for a in $APPS; do
    case $a in lulesh|minife) m=8 ;; *) m=4 ;; esac
    env "$FASTRR_VISIBLE=$G" PYTHONPATH=$FASTRR_PYLIB $FASTRR_PYTHON -u $FASTRR/scripts/record_app.py \
      $st $a --keep all --memsize $m > $L/record-$a.log 2>&1 || fails=$((fails+1))
  done
  return $fails
}
noise() {
  wait_free; local t0=$(date +%s)
  $JOB single-noise-job $G $st measure_noise.py --stage $st --out $X/noise --gpus $G > $L/noise.log 2>&1
  [ -n "$(foreign_between $t0 $(date +%s))" ] && { echo "noise overlapped another user's job"; return 3; }
  return 0
}
kept() {
  py - "$X/noise/noise.csv" "$X/$st/kernels" "$X/kept.txt" "$X/grid.txt" "$SUMMARY" > $L/kept.log 2>&1 <<'PY'
import glob, json, os, sys
import pandas as pd
noise, regs, kept_out, grid_out, summary = sys.argv[1:6]
trip = {}
for reg in glob.glob(f'{regs}/*.json'):
    app = os.path.basename(reg)[:-5]
    for line, js in json.load(open(reg)).items():
        trip[(app, int(line))] = json.load(open(js)).get('LoopTripCount') or 0
d = pd.read_csv(noise).dropna()
t = d[d.config == 'default'].groupby(['app', 'line']).seconds.median() * 1e3
rows = [(a, l, ms, trip.get((a, l), 0)) for (a, l), ms in t.items()]
keep = [(a, l) for a, l, ms, tc in rows if 0.1 <= ms <= 100 and tc > 0]
for a, l, ms, tc in rows:
    why = 'kept' if (a, l) in keep else ('no trip count' if tc <= 0 else 'outside 0.1-100 ms')
    print(f'{a:12s} {l:5d} {ms:10.3f} ms  trip {tc:10d}  {why}')
print(f'\nkept {len(keep)} of {len(rows)} recorded kernels (trip count, 0.1-100 ms)')
extra = [tuple(s.split()) for s in summary.split('|')]
extra = [(a, int(l)) for a, l in extra if (a, int(l)) not in keep]
print('tuning-time-table kernels added to the grids:', ', '.join(f'{a} l{l}' for a, l in extra) or 'none')
open(kept_out, 'w').write(''.join(f'{a} {l}\n' for a, l in keep))
open(grid_out, 'w').write(''.join(f'{a} {l}\n' for a, l in keep + extra))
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
      $JOB grid-$a-$l $G $st grid.py --stage $st --kernels $a:$l > $L/grid-$a-$l.log 2>&1 < /dev/null
      tries=$((tries+1))
      if [ -f $out ] && [ -n "$(foreign_between $t0 $(date +%s))" ]; then
        echo "$(date -Is) grid $a l$l overlapped another user's job; redoing"
        rm -f $out ${out%.csv}.meta.json
      fi
    done
    [ -f $out ] || { echo "$(date -Is) grid $a l$l failed"; fails=$((fails+1)); }
  done < $X/grid.txt
  return $fails
}
pool() { py $FASTRR/scripts/make_pool.py --grids $X/grids --out $FASTRR_POOL > $L/make_pool.log 2>&1; }
refs() {
  local fails=0
  for a in $(apps); do
    local p; case $a in lulesh|minife) p=loko ;; *) p=loao ;; esac
    wait_free; local t0=$(date +%s)
    $JOB ref-$a $G $st run_tuner.py --stage $st --app $a --lines $(by_app $a) --pool $p \
      --methods final-wave,tpe-batch-nocls --out $X/$st/runs --validation-name validation-ref.csv \
      > $L/ref-$a.log 2>&1 < /dev/null
    [ -n "$(foreign_between $t0 $(date +%s))" ] && echo "ref $a $t0 $(date +%s)" >> $X/single/contaminated.txt
    [ "$(cat $X/exit/ref-$a.txt)" = 0 ] || fails=$((fails+1))
  done
  return $fails
}

echo "$(date -Is) start GPU $G, pool $FASTRR_POOL"
monitor & MON=$!; trap "kill $MON 2>/dev/null" EXIT
phase record record
phase noise noise
phase kept kept
phase grids grids
phase pool pool
phase refs refs
echo "$(date -Is) end"
