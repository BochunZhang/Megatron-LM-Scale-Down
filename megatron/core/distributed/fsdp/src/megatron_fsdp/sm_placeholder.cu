// Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace {
constexpr int kThreads = 512;
constexpr int kSharedBytes = 128 * 1024;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* reason = nullptr;
        cuGetErrorString(status, &reason);
        throw std::runtime_error(std::string("FSDP placeholder: ") +
                                 (reason ? reason : std::to_string(status)));
    }
}

// Only the leader polls. Keep all warps resident until the layer signals release.
__global__ void fsdpPlaceholder(unsigned* flags) {
    if (threadIdx.x == 0) {
        atomicAdd_system(flags, 1u);
        while (!reinterpret_cast<volatile unsigned*>(flags)[1]) __nanosleep(1024);
    }
    __syncthreads();
}

void configure() {
    check(cudaFuncSetAttribute(fsdpPlaceholder, cudaFuncAttributeMaxDynamicSharedMemorySize,
                               kSharedBytes));
    int resident = 0;
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &resident, fsdpPlaceholder, kThreads, kSharedBytes));
    if (resident != 1) throw std::runtime_error("Expected one placeholder CTA per SM");
}

// The compute and idle streams fork after reset. Only the compute stream
// waits for the arrival count. Waiting for kernel completion here would deadlock.
void waitReady(cudaStream_t stream, CUdeviceptr count, unsigned blocks) {
    cudaStreamCaptureStatus status;
    check(cudaStreamIsCapturing(stream, &status));
    if (status == cudaStreamCaptureStatusNone) {
        check(cuStreamWaitValue32(stream, count, blocks, CU_STREAM_WAIT_VALUE_EQ));
        return;
    }

    cudaGraph_t graph;
    const cudaGraphNode_t* deps = nullptr;
    size_t size = 0;
#if CUDART_VERSION >= 13000
    check(cudaStreamGetCaptureInfo(stream, &status, nullptr, &graph, &deps, nullptr, &size));
#else
    check(cudaStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &deps, &size));
#endif
    if (status != cudaStreamCaptureStatusActive || size != 1 || !deps)
        throw std::runtime_error("Expected one captured placeholder reset dependency");
    CUstreamBatchMemOpParams op{};
    op.waitValue.operation = CU_STREAM_MEM_OP_WAIT_VALUE_32;
    op.waitValue.address = count;
    op.waitValue.value = blocks;
    op.waitValue.flags = CU_STREAM_WAIT_VALUE_EQ;
    CUDA_BATCH_MEM_OP_NODE_PARAMS params{};
    check(cuCtxGetCurrent(&params.ctx));
    params.count = 1;
    params.paramArray = &op;
    CUgraphNode wait, parent = reinterpret_cast<CUgraphNode>(deps[0]);
    check(cuGraphAddBatchMemOpNode(&wait, reinterpret_cast<CUgraph>(graph), &parent, 1, &params));
    auto node = reinterpret_cast<cudaGraphNode_t>(wait);
#if CUDART_VERSION >= 13000
    check(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1, cudaStreamSetCaptureDependencies));
#else
    check(cudaStreamUpdateCaptureDependencies(stream, &node, 1, cudaStreamSetCaptureDependencies));
#endif
}

void start(uintptr_t address, unsigned blocks, uintptr_t idle, uintptr_t compute) {
    auto stream = reinterpret_cast<cudaStream_t>(idle);
    auto flags = reinterpret_cast<unsigned*>(address);
    // This extension launches outside NCCL. Explicitly cluster the two idle CTAs.
    const char* cga = std::getenv("NCCL_CGA_CLUSTER_SIZE");
    // Allow a matched independent-CTA control without changing NCCL itself.
    if (const char* override_size = std::getenv("FSDP3_PLACEHOLDER_CLUSTER_SIZE")) {
        cga = override_size;
    }
    if (blocks == 2 && cga && std::string(cga) == "2") {
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeClusterDimension;
        attr.val.clusterDim = {2, 1, 1};
        cudaLaunchConfig_t config{};
        config.gridDim = dim3(blocks);
        config.blockDim = dim3(kThreads);
        config.dynamicSmemBytes = kSharedBytes;
        config.stream = stream;
        config.attrs = &attr;
        config.numAttrs = 1;
        check(cudaLaunchKernelEx(&config, fsdpPlaceholder, flags));
    } else {
        fsdpPlaceholder<<<blocks, kThreads, kSharedBytes, stream>>>(flags);
        check(cudaGetLastError());
    }
    try {
        waitReady(reinterpret_cast<cudaStream_t>(compute), address, blocks);
    } catch (...) {
        // A failed eager wait must not leave an infinite kernel behind.
        cudaMemsetAsync(flags + 1, 1, sizeof(unsigned), reinterpret_cast<cudaStream_t>(compute));
        throw;
    }
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("configure", &configure);
    module.def("start", &start);
}
