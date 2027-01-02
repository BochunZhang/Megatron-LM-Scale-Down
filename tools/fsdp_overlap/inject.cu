// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <stdint.h>
using Word = unsigned long long;

__device__ __forceinline__ void change(unsigned* local, unsigned* mc, Word action, unsigned delta) {
  if (action == 2) {
    // Every requester owns one reference on every LSA rank, including itself.
    asm volatile("multimem.red.relaxed.sys.global.add.u32 [%0], %1;"
                 :: "l"(mc + 1), "r"(delta) : "memory");
  } else if (action) {
    atomicAdd(local + action - 1, delta);
  }
}

extern "C" __device__ __noinline__ void fsdp_edge(int taken, Word* table, volatile unsigned* active,
    unsigned* local, unsigned* mc, int timing, int entry) {
  if (!*active) return;
  unsigned lane;
  asm("mov.u32 %0, %%laneid;" : "=r"(lane));
  unsigned mask = __ballot_sync(__activemask(), taken != 0);
  if (lane != __ffs(mask) - 1) return;
  Word cursor = table[0];
  Word* row = table + 4 * (1 + cursor);
  if (entry) {
    Word start;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    atomicCAS(row + 2, 0ULL, start);
    return;
  }
  // All lanes that actually take EXIT contribute, including early and partial warps.
  // NVBit tool functions do not share the target kernel parameter layout.
  Word threads = row[0] >> 8;
  Word count = __popc(mask);
  Word total = atomicAdd(table + 1, count) + count;
  if (!threads) {
    // Blackwell cluster launch control can cancel CTA launches. No EXIT
    // instruction exists for canceled CTAs. A dependent graph node retires
    // the occurrence and clears the request after all surviving CTAs finish.
    if (timing) {
      Word end;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
      atomicMax(row + 3, end);
    } else if (total == count) {
      change(local, mc, row[0] & 255, 1u);
    }
    return;
  }
  // A mismatch remains visible in the header. Report it on the host.
  if (total != threads) return;
  if (timing) {
    Word end;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
    row[3] = end;
  } else {
    // Adjacent windows acquire before releasing to avoid a transient zero.
    change(local, mc, row[0] & 255, 1u);
    change(local, mc, row[1], ~0u);
  }
  ++table[3];
  table[1] = 0;
  table[0] = cursor + 1 == table[2] ? 0 : cursor + 1;
}
