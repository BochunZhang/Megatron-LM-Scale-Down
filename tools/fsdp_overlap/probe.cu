// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
constexpr size_t Packs = (16 << 20) / sizeof(uint4);
struct State {
  unsigned requests[3], ready, stop, expired;
};

__device__ __forceinline__ uint64_t now() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// Independent synthetic AG stores and RS loads use disjoint rank slices.
// Parked CTAs launch the exact same binary, geometry and register allocation.
__global__ void traffic(State* state, State* mc, unsigned rank, unsigned size, int busy, bool agOnly) {
  auto local = reinterpret_cast<uint4*>(reinterpret_cast<char*>(state) + 4096);
  auto multi = reinterpret_cast<uint4*>(reinterpret_cast<char*>(mc) + 4096);
  unsigned half = agOnly ? blockDim.x : blockDim.x / 2;
  unsigned index = blockIdx.x * half + threadIdx.x % half;
  unsigned stride = gridDim.x * half;
  uint64_t start = now();
  __shared__ unsigned done;
  __syncthreads();
  if (!threadIdx.x) atomicAdd(&state->ready, 1u);
  for (;;) {
    if (!threadIdx.x) {
      done = *reinterpret_cast<volatile unsigned*>(&state->stop);
      if (now() - start > 30000000000ULL) {
        atomicExch(&state->expired, 1u);
        done = 1;
      }
    }
    __syncthreads();
    if (done) return;
    if (busy) {
      #pragma unroll
      for (unsigned u = 0; u < 8; ++u) {
        size_t offset = rank * Packs + ((index + u * stride) % Packs);
        uint4 v;
        if (threadIdx.x < half) {
          v = local[offset];
          asm volatile("multimem.st.global.v4.f32 [%0],{%1,%2,%3,%4};"
                       :: "l"(multi + size * Packs + offset), "r"(v.x), "r"(v.y),
                          "r"(v.z), "r"(v.w) : "memory");
        } else {
          asm volatile("multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3},[%4];"
                       : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
                       : "l"(multi + 2 * size * Packs + offset) : "memory");
          local[3 * size * Packs + offset] = v;
        }
      }
      index = (index + 8 * stride) % Packs;
    } else __nanosleep(128);
    __syncthreads();
  }
}
}  // namespace

#define TRY(call) do { auto r = (call); if (r != cudaSuccess) return int(r); } while (0)

extern "C" __attribute__((visibility("default")))
int fsdpProbe(void* raw, void* multicast, int rank, int size, int ctas, int warps,
                         int busy, cudaStream_t stream) {
  auto* s = static_cast<State*>(raw);
  auto* mc = static_cast<State*>(multicast);
  TRY(cudaMemsetAsync(&s->ready, 0, 3 * sizeof(unsigned), stream));
  TRY(cudaStreamSynchronize(stream));
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = ctas;
  attrs[0].val.clusterDim.y = attrs[0].val.clusterDim.z = 1;
  attrs[1].id = cudaLaunchAttributeClusterSchedulingPolicyPreference;
  attrs[1].val.clusterSchedulingPolicyPreference = cudaClusterSchedulingPolicySpread;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(ctas);
  config.blockDim = dim3(warps ? 64 * warps : 512);
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = 2;
  TRY(cudaLaunchKernelEx(&config, traffic, s, mc, unsigned(rank), unsigned(size), busy, warps == 0));
  TRY(cudaGetLastError());
  return 0;
}

extern "C" __attribute__((visibility("default")))
int fsdpStop(void* raw, cudaStream_t stream) {
  auto* s = static_cast<State*>(raw);
  TRY(cudaStreamSynchronize(stream));
  unsigned expired;
  TRY(cudaMemcpy(&expired, &s->expired, sizeof(expired), cudaMemcpyDeviceToHost));
  return expired ? -1 : 0;
}

// Dynamic grids have a data-dependent number of EXITs. CUDA completion
// provides the exact end boundary, including on partial cluster stripes.
using Word = unsigned long long;
__global__ void finishDynamic(Word* table, unsigned* local, unsigned* mc,
                              unsigned* active, int timing, unsigned ordinal) {
  if (!*active) return;
  if (table[0] != ordinal || !table[1]) {
    table[3] = 1ULL << 60;
    return;
  }
  Word clear = table[4 * (1 + ordinal) + 1];
  if (!timing && clear) {
    if (clear == 2) {
      asm volatile("multimem.red.relaxed.sys.global.add.u32 [%0], %1;"
                   :: "l"(mc + 1), "r"(~0u) : "memory");
    } else atomicAdd(local + clear - 1, ~0u);
  }
  table[1] = 0;
  ++table[3];
  table[0] = ordinal + 1 == table[2] ? 0 : ordinal + 1;
}

extern "C" int fsdpFinishNode(cudaGraph_t graph, cudaGraphNode_t parent,
    cudaGraphNode_t* node, Word* table, unsigned* local, unsigned* mc,
    unsigned* active, int timing, unsigned ordinal) {
  void* args[] = {&table, &local, &mc, &active, &timing, &ordinal};
  cudaKernelNodeParams params{};
  params.func = (void*)finishDynamic;
  params.gridDim = dim3(1);
  params.blockDim = dim3(1);
  params.kernelParams = args;
  return cudaGraphAddKernelNode(node, graph, &parent, 1, &params);
}
