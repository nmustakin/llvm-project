#!/bin/bash
# Build stage 2 (this branch, rr-taco-space): clang/lld + openmp/offload with the NVPTX device
# RTL, GCC 12, Release + assertions, and zstd (FASTRR_ZSTD) for the compressed recordings.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
X=$FASTRR_EXP/build; mkdir -p $X
SRC=$LLVM_SRC
B=$FASTRR_STAGE2_BUILD
echo "start $(date -Is) src=$(git -C $SRC rev-parse HEAD)"
set -o pipefail
if [ ! -f $B/CMakeCache.txt ]; then
  CMAKE_PREFIX_PATH=$FASTRR_ZSTD CC=$FASTRR_CC CXX=$FASTRR_CXX cmake -S $SRC/llvm -B $B \
    -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_ASSERTIONS=ON \
    -DLLVM_ENABLE_PROJECTS="clang;lld" \
    -DLLVM_ENABLE_RUNTIMES="openmp;offload" \
    -DLLVM_RUNTIME_TARGETS="default;nvptx64-nvidia-cuda" \
    -DRUNTIMES_nvptx64-nvidia-cuda_LLVM_ENABLE_RUNTIMES=openmp \
    -DLLVM_TARGETS_TO_BUILD="X86;NVPTX" \
    -DLLVM_OPTIMIZED_TABLEGEN=ON -DLLVM_APPEND_VC_REV=OFF \
    -DLLVM_ENABLE_ZSTD=FORCE_ON -Dzstd_DIR=$FASTRR_ZSTD/lib/cmake/zstd \
    -DLIBOMPTARGET_ENABLE_DEBUG=ON || { echo 1 > $X/stage2.exit; exit 1; }
fi
# Hosts whose newest GCC lacks its C++ headers (Ubuntu 24.04 with gcc-14 runtime libraries only):
# clang.cfg and clang++.cfg next to clang select FASTRR_GCC_INSTALL_DIR for every compile.
if [ -n "$FASTRR_GCC_INSTALL_DIR" ]; then
  mkdir -p $B/bin
  for d in clang clang++; do echo "--gcc-install-dir=$FASTRR_GCC_INSTALL_DIR" > $B/bin/$d.cfg; done
fi
CMAKE_PREFIX_PATH=$FASTRR_ZSTD nice -n 19 make -C $B -j$FASTRR_JOBS
rc=$?
echo "$rc" > $X/stage2.exit
echo "end $(date -Is) rc=$rc"
exit $rc
