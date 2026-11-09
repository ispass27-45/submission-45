#ifndef FIDESLIB_PEERUTILS_CUH
#define FIDESLIB_PEERUTILS_CUH

#include "CudaUtils.cuh"
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#undef duration

#ifndef __HIP_DEVICE_COMPILE__
#include <atomic>
#endif

namespace FIDESlib {

bool is_stream_being_captured(hipStream_t stream);

void verify_all_streams_joined(hipStream_t main_stream);

const char* getNodeTypeName(hipGraphNodeType type);

void printGraphDependencies(hipGraph_t graph, const char* name = "Graph");

bool pathExists(hipGraphNode_t source, hipGraphNode_t sink, const std::vector<hipGraphNode_t>& all_nodes, std::set<uintptr_t>& visited);

void printGraphDependencies2(hipGraph_t graph, const char* name = "Graph");

__global__ void p2p_transfer_1d(const float* __restrict__ src,
    float* __restrict__ dst,
    size_t n
);

void transferKernel(float* src, float* dst, size_t elems, hipStream_t s, int src_dev, int dst_dev, size_t involved_sm = 4);

__global__ void notify_kernel(volatile uint32_t* gpu_complete_flag, uint32_t value);

struct TimelineSemaphore {
#ifdef __HIP_DEVICE_COMPILE__
    uint64_t value{ 0 };
#else
    std::atomic<uint64_t> value{ 0 };
#endif
    char pad[120];
};

__global__ void notify_kernel_hostpin(TimelineSemaphore* gpu_complete_flag, uint64_t value);

void notifyKernel(TimelineSemaphore* gpu1_complete_flag, uint64_t value, hipStream_t s);

__global__ void p2p_polling_kernel(volatile uint32_t* completion_flag, uint32_t value
);

__global__ void hostpin_polling_kernel(TimelineSemaphore* completion_flag,
    uint64_t value
);

void pollingKernel(TimelineSemaphore* gpu1_complete_flag, uint64_t value, hipStream_t s);

[[maybe_unused]] __global__ static void dummy_kernel() {
}
}
#endif
