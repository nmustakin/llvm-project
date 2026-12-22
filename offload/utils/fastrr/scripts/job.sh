#!/bin/bash
# usage: job.sh <tag> <GPU> <stage1|stage2|energy> <script.py> <args...>   (inside rr_current.sif on NVIDIA)
# Runs a Python script of this experiment on one GPU with the tuner's environment and the
# stage's LLVM build, and leaves its exit code in exit/<tag>.txt. Stage 2 replays with
# --relocate (the space-saving changes).
tag=$1; g=$2; st=$3; script=$4; shift 4
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
X=$FASTRR_EXP
# The host compilers of env.sh (FASTRR_CC, FASTRR_CXX; GCC 12 in rr_current.sif) as gcc/g++, as
# update-gcc.sh of openmp-rr does.
if [ -x "$FASTRR_CC" ] && [ -x "$FASTRR_CXX" ]; then
  mkdir -p /tmp/fastrr-cc-$USER
  ln -sf "$FASTRR_CC" /tmp/fastrr-cc-$USER/gcc; ln -sf "$FASTRR_CXX" /tmp/fastrr-cc-$USER/g++
  export PATH="/tmp/fastrr-cc-$USER:$PATH"
fi
export PYTHONPATH=$FASTRR_PYLIB${PYTHONPATH:+:$PYTHONPATH}
export CUDA_DEVICE_ORDER=PCI_BUS_ID $FASTRR_VISIBLE=$g RR_TIMING_TRIES=2 RR_RANK_CACHE=$X/rank-cache
case $st in
  stage1) export RR_UPSTREAM_BUILD=$FASTRR_STAGE1_BUILD ;;
  stage2) export RR_UPSTREAM_BUILD=$FASTRR_STAGE2_BUILD
          export RR_UPSTREAM_REPLAY_FLAGS=--relocate ;;
  # Stage 2 with kernel energy in every full measurement (window RR_ENERGY_MIN_MS, default
  # 1000 ms; NVML on NVIDIA, the hwmon power file on AMD) and, with RR_UPSTREAM_METRICS=1,
  # CUPTI metrics on NVIDIA.
  energy) export RR_UPSTREAM_BUILD=$FASTRR_ENERGY_BUILD
          export RR_UPSTREAM_REPLAY_FLAGS=--relocate RR_UPSTREAM_ENERGY=1
          export RR_ENERGY_MIN_MS=${RR_ENERGY_MIN_MS:-1000} RR_UPSTREAM_METRICS=${RR_UPSTREAM_METRICS:-0}
          export LD_LIBRARY_PATH=$FASTRR_NVMETRICS${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
  *) echo "unknown stage $st"; exit 2 ;;
esac
mkdir -p $X/exit
date; rc=0
$FASTRR_PYTHON -u $FASTRR/scripts/$script "$@" || rc=$?
echo $rc > $X/exit/$tag.txt; date
