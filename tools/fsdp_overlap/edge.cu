// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda_runtime.h>

__device__ void signalRequest(unsigned* flags, unsigned* mc, int mode, unsigned delta) {
  if (mode == 2) {
    asm volatile("multimem.red.relaxed.sys.global.add.u32 [%0], %1;"
                 :: "l"(mc + 1), "r"(delta) : "memory");
  } else if (mode) atomicAdd(flags + mode - 1, delta);
}

__global__ void fsdpPolicyEdge(unsigned* flags, unsigned* mc, int acquire, int release) {
  signalRequest(flags, mc, acquire, 1);
  signalRequest(flags, mc, release, ~0u);
}

extern "C" int fsdpGraphEdge(cudaGraph_t graph, cudaGraphNode_t parent, cudaGraphNode_t* out,
                             unsigned* flags, unsigned* mc, int acquire, int release) {
  void* args[] = {&flags, &mc, &acquire, &release};
  cudaKernelNodeParams p{};
  p.func = (void*)fsdpPolicyEdge;
  p.gridDim = p.blockDim = dim3(1);
  p.kernelParams = args;
  return cudaGraphAddKernelNode(out, graph, &parent, 1, &p);
}
