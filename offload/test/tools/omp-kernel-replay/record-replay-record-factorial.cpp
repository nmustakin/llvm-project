// clang-format off
// RUN: %libomptarget-compilexx-generic
// Record with each combination of output diff (d), block store (b) and input
// and output compression (c), and replay each recording with verification.
// RUN: rm -rf %t.d0b0c0 %t.d0b0c1 %t.d0b1c0 %t.d0b1c1 %t.d1b0c0 %t.d1b0c1 %t.d1b1c0 %t.d1b1c1
// RUN: mkdir -p %t.d0b0c0
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=0 LIBOMPTARGET_RECORD_BLOCK_STORE=0 LIBOMPTARGET_RECORD_COMPRESS_INPUT=0 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=0 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d0b0c0 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d0b0c1
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=0 LIBOMPTARGET_RECORD_BLOCK_STORE=0 LIBOMPTARGET_RECORD_COMPRESS_INPUT=1 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=1 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d0b0c1 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d0b1c0
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=0 LIBOMPTARGET_RECORD_BLOCK_STORE=1 LIBOMPTARGET_RECORD_COMPRESS_INPUT=0 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=0 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d0b1c0 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d0b1c1
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=0 LIBOMPTARGET_RECORD_BLOCK_STORE=1 LIBOMPTARGET_RECORD_COMPRESS_INPUT=1 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=1 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d0b1c1 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d1b0c0
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=1 LIBOMPTARGET_RECORD_BLOCK_STORE=0 LIBOMPTARGET_RECORD_COMPRESS_INPUT=0 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=0 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d1b0c0 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d1b0c1
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=1 LIBOMPTARGET_RECORD_BLOCK_STORE=0 LIBOMPTARGET_RECORD_COMPRESS_INPUT=1 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=1 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d1b0c1 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d1b1c0
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=1 LIBOMPTARGET_RECORD_BLOCK_STORE=1 LIBOMPTARGET_RECORD_COMPRESS_INPUT=0 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=0 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d1b1c0 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: mkdir -p %t.d1b1c1
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=1 LIBOMPTARGET_RECORD_BLOCK_STORE=1 LIBOMPTARGET_RECORD_COMPRESS_INPUT=1 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=1 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d1b1c1 %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: ls %t.d0b0c0/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b0c1/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b1c0/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b1c1/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d1b0c0/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d1b0c1/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d1b1c0/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d1b1c1/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b0c0/*.json | xargs -I {} %omp-kernel-replay --verify --relocate {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d1b1c1/*.json | xargs -I {} %omp-kernel-replay --verify --relocate {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b1c1/*.json | xargs -I {} %omp-kernel-replay --verify --relocate {} | FileCheck --check-prefix=VERIFY %s
//
// Inputs: full copies without the block store and compression, the block
// format otherwise.
// RUN: not test -e %t.d1b0c0/record_blocks.0.store
// RUN: ls %t.d1b0c0/*.record_input | xargs -I {} sh -c 'test $(wc -c < {}) -ge 16777216'
// RUN: ls %t.d1b0c1/*.record_input %t.d1b1c0/*.record_input | xargs -I {} sh -c 'test $(wc -c < {}) -lt 16384'
// Without deduplication, every block of both inputs is stored, compressed:
// 2 x 16 MiB / 64 KiB = 512 blocks, more than the store with deduplication.
// RUN: sh -c 'test $(wc -c < %t.d1b0c1/record_blocks.0.store) -lt 1048576'
// RUN: sh -c 'test $(wc -c < %t.d1b0c1/record_blocks.0.store) -gt $(wc -c < %t.d1b1c1/record_blocks.0.store)'
// With deduplication but no compression, the few distinct blocks are raw.
// RUN: sh -c 'test $(wc -c < %t.d1b1c0/record_blocks.0.store) -ge 65536'
// RUN: sh -c 'test $(wc -c < %t.d1b1c0/record_blocks.0.store) -lt 1048576'
//
// Outputs: a full output covers the 16 MiB even where the kernel changed only
// half of it, and the diff is smaller. Both are compressed with c=1.
// RUN: ls %t.d0b0c0/*.record_output | xargs -I {} sh -c 'test $(wc -c < {}) -ge 16777216'
// RUN: sh -c 'test $(cat %t.d1b0c0/*.record_output | wc -c) -lt $(cat %t.d0b0c0/*.record_output | wc -c)'
// RUN: ls %t.d0b0c1/*.record_output | xargs -I {} sh -c 'head -c 8 {} | grep -q OMPRRDZ1'
// RUN: ls %t.d0b0c1/*.record_output | xargs -I {} sh -c 'test $(wc -c < {}) -lt 1048576'
// Whole outputs in the block format, in the store of the inputs, without the
// output diff (o): the outputs are block lists, their blocks deduplicated
// against the inputs, and they verify, also relocated and after compaction.
// RUN: rm -rf %t.d0b1c0o %t.d0b1c1o
// RUN: mkdir -p %t.d0b1c0o %t.d0b1c1o
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=0 LIBOMPTARGET_RECORD_OUTPUT_BLOCKS=1 LIBOMPTARGET_RECORD_BLOCK_STORE=1 LIBOMPTARGET_RECORD_COMPRESS_INPUT=0 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=0 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d0b1c0o %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: env LIBOMPTARGET_RECORD=1 LIBOMPTARGET_RECORD_OUTPUT_DIFF=0 LIBOMPTARGET_RECORD_OUTPUT_BLOCKS=1 LIBOMPTARGET_RECORD_BLOCK_STORE=1 LIBOMPTARGET_RECORD_COMPRESS_INPUT=1 LIBOMPTARGET_RECORD_COMPRESS_OUTPUT=1 LIBOMPTARGET_RECORD_MEMSIZE=536870912 LIBOMPTARGET_RECORD_DIR=%t.d0b1c1o %libomptarget-run-generic 2>&1 | %fcheck-generic
// RUN: ls %t.d0b1c0o/*.record_output | xargs -I {} sh -c 'head -c 8 {} | grep -q OMPRRBL2'
// RUN: ls %t.d0b1c0o/*.record_output | xargs -I {} sh -c 'test $(wc -c < {}) -lt 16384'
// RUN: sh -c 'test $(wc -c < %t.d0b1c0o/record_blocks.0.store) -lt 1048576'
// RUN: ls %t.d0b1c0o/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b1c1o/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// RUN: ls %t.d0b1c1o/*.json | xargs -I {} %omp-kernel-replay --verify --relocate {} | FileCheck --check-prefix=VERIFY %s
// RUN: %omp-kernel-replay --compact-store %t.d0b1c1o
// RUN: ls %t.d0b1c1o/*.json | xargs -I {} %omp-kernel-replay --verify {} | FileCheck --check-prefix=VERIFY %s
// clang-format on

// REQUIRES: gpu

// UNSUPPORTED: aarch64-unknown-linux-gnu
// UNSUPPORTED: x86_64-unknown-linux-gnu
// UNSUPPORTED: s390x-ibm-linux-gnu
// UNSUPPORTED: intelgpu

// VERIFY-COUNT-2: Replay done, device memory verified

#include <cstddef>
#include <cstdint>
#include <cstdio>

int main() {
  constexpr size_t Size = 2 * 1024 * 1024;
  uint64_t *A = new uint64_t[Size];
  for (size_t I = 0; I < Size; ++I)
    A[I] = 7;

  // Two kernels that see mostly the same memory; the second one changes half
  // of it.
#pragma omp target data map(tofrom : A[0 : Size])
  {
#pragma omp target teams distribute parallel for
    for (size_t I = 0; I < Size; ++I)
      A[I] += 1;
#pragma omp target teams distribute parallel for
    for (size_t I = 0; I < Size / 2; ++I)
      A[I] *= 2;
  }

  uint64_t Sum = 0;
  for (size_t I = 0; I < Size; ++I)
    Sum += A[I];

  // CHECK: PASS
  if (Sum == Size / 2 * 16 + Size / 2 * 8)
    printf("PASS\n");

  delete[] A;
}
