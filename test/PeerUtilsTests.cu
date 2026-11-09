#include <cstddef>
#include <errno.h>
#include <rccl.h>

#include <iomanip>

#include <CudaUtils.cuh>
#include <PeerUtils.cuh>
#include <chrono>
#include <cmath>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <vector>

#include <omp.h>

#define HIP_CHECK(stmt)                                                                                                  \
    do {                                                                                                                  \
        hipError_t err = (stmt);                                                                                         \
        if (err != hipSuccess) {                                                                                         \
            std::cerr << "CUDA error: " << hipGetErrorString(err) << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            FIDESlib::breakpoint();                                                                                       \
        }                                                                                                                 \
    } while (0)

static void init_host_data(std::vector<float>& h, float seed) {
    for (size_t i = 0; i < h.size(); ++i) {
        h[i] = seed + static_cast<float>(i) * 0.001f;
    }
}

static void expect_equal(const std::vector<float>& a, const std::vector<float>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_FLOAT_EQ(a[i], b[i]) << "mismatch at index " << i;
    }
}

static void safe_enable_p2p(int src_gpu, int dst_gpu) {
    int can_access = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&can_access, src_gpu, dst_gpu));

    if (!can_access) {
        std::cout << "  P2P not available: GPU " << src_gpu << " -> GPU " << dst_gpu << std::endl;
        return;
    }

    HIP_CHECK(hipSetDevice(src_gpu));

    hipError_t err = hipDeviceEnablePeerAccess(dst_gpu, 0);

    if (err == hipErrorPeerAccessAlreadyEnabled) {
        std::cout << "  P2P already enabled: GPU " << src_gpu << " -> GPU " << dst_gpu << std::endl;
        return;
    } else if (err == hipSuccess) {
        std::cout << "  P2P enabled: GPU " << src_gpu << " -> GPU " << dst_gpu << std::endl;
        return;
    } else {
        std::cerr << "  Failed to enable P2P: GPU " << src_gpu << " -> GPU " << dst_gpu << ": " << hipGetErrorString(err) << std::endl;
        return;
    }
}

[[maybe_unused]] static void safe_disable_p2p(int src_gpu, int dst_gpu) {
    HIP_CHECK(hipSetDevice(src_gpu));
    hipError_t err = hipDeviceDisablePeerAccess(dst_gpu);

    if (err == hipErrorPeerAccessNotEnabled) {

        return;
    } else if (err == hipSuccess) {
        std::cout << "  P2P disabled: GPU " << src_gpu << " -> GPU " << dst_gpu << std::endl;
    } else {
        std::cerr << "  Warning: Failed to disable P2P: GPU " << src_gpu << " -> GPU " << dst_gpu << ": " << hipGetErrorString(err) << std::endl;
    }
}

static void run_p2p_test(int devSrc, int devDst, size_t n) {
    HIP_CHECK(hipSetDevice(devSrc));
    float* d_src = nullptr;
    HIP_CHECK(hipMalloc(&d_src, n * sizeof(float)));

    HIP_CHECK(hipSetDevice(devDst));
    float* d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_dst, n * sizeof(float)));

    uint32_t* d_flag = nullptr;
    HIP_CHECK(hipMalloc(&d_flag, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)));

    std::vector<float> h_src(n), h_dst(n);
    init_host_data(h_src, 1.0f);

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), n * sizeof(float), hipMemcpyHostToDevice));

    HIP_CHECK(hipSetDevice(devSrc));
    hipStream_t sSrc;
    HIP_CHECK(hipStreamCreate(&sSrc));

    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);

    FIDESlib::p2p_transfer_1d<<<blocks, threads, 0, sSrc>>>(d_src, d_dst, n);
    HIP_CHECK(hipGetLastError());

    uint32_t expectedValue = 1;
    FIDESlib::notify_kernel<<<1, 32, 0, sSrc>>>(d_flag, expectedValue);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipSetDevice(devDst));
    hipStream_t sDst;
    HIP_CHECK(hipStreamCreate(&sDst));

    FIDESlib::p2p_polling_kernel<<<1, 256, 0, sDst>>>(d_flag, expectedValue);
    HIP_CHECK(hipGetLastError());

    HIP_CHECK(hipStreamSynchronize(sDst));

    HIP_CHECK(hipMemcpy(h_dst.data(), d_dst, n * sizeof(float), hipMemcpyDeviceToHost));

    expect_equal(h_src, h_dst);

    HIP_CHECK(hipStreamDestroy(sSrc));
    HIP_CHECK(hipStreamDestroy(sDst));

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipFree(d_src));

    HIP_CHECK(hipSetDevice(devDst));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_flag));
}

static void run_p2p_test_graph(int devSrc, int devDst, size_t n) {
    HIP_CHECK(hipSetDevice(devSrc));
    float* d_src = nullptr;
    HIP_CHECK(hipMalloc(&d_src, n * sizeof(float)));

    HIP_CHECK(hipSetDevice(devDst));
    float* d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_dst, n * sizeof(float)));

    FIDESlib::TimelineSemaphore* d_flag = nullptr;
    HIP_CHECK(hipMalloc(&d_flag, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)));

    std::vector<float> h_src(n), h_dst(n);
    init_host_data(h_src, 1.0f);

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), n * sizeof(float), hipMemcpyHostToDevice));

    HIP_CHECK(hipSetDevice(devSrc));
    hipStream_t sSrc;
    HIP_CHECK(hipStreamCreate(&sSrc));

    HIP_CHECK(hipStreamBeginCapture(sSrc, hipStreamCaptureModeGlobal));

    HIP_CHECK(hipSetDevice(devDst));
    hipStream_t sDst;
    HIP_CHECK(hipStreamCreate(&sDst));

    HIP_CHECK(hipSetDevice(devSrc));

    hipEvent_t event0;
    HIP_CHECK(hipEventCreateWithFlags(&event0, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(event0, sSrc));
    HIP_CHECK(hipStreamWaitEvent(sDst, event0));

    HIP_CHECK(hipEventDestroy(event0));

    if (0) {
        int threads = 256;
        int blocks = static_cast<int>((n + threads - 1) / threads);

        FIDESlib::p2p_transfer_1d<<<blocks, threads, 0, sSrc>>>(d_src, d_dst, n);
    } else {
        FIDESlib::transferKernel(d_src, d_dst, n, sSrc, devSrc, devDst);
    }
    HIP_CHECK(hipGetLastError());

    uint32_t expectedValue = 1;

    if (0) {
        FIDESlib::notify_kernel_hostpin<<<1, 32, 0, sSrc>>>(d_flag, expectedValue);
    } else {
        FIDESlib::notifyKernel(d_flag, expectedValue, sSrc);
    }
    HIP_CHECK(hipGetLastError());

    if (0) {
        FIDESlib::hostpin_polling_kernel<<<1, 32, 0, sDst>>>(d_flag, expectedValue);
    } else {
        FIDESlib::pollingKernel(d_flag, expectedValue, sDst);
    }

    HIP_CHECK(hipGetLastError());

    hipEvent_t event1;

    HIP_CHECK(hipSetDevice(devDst));
    HIP_CHECK(hipEventCreateWithFlags(&event1, hipEventDisableTiming));
    HIP_CHECK(hipEventRecord(event1, sDst));
    HIP_CHECK(hipStreamWaitEvent(sSrc, event1));

    HIP_CHECK(hipEventDestroy(event1));
    {
        hipGraph_t graph;
        HIP_CHECK(hipStreamEndCapture(sSrc, &graph));

        hipGraphExec_t exec;
        HIP_CHECK(hipGraphInstantiate(&exec, graph, NULL, NULL, 0));

        HIP_CHECK(hipGraphLaunch(exec, sSrc));
        HipCheckErrorMod;
        HIP_CHECK(hipGraphDestroy(graph));
        HIP_CHECK(hipGraphExecDestroy(exec));
        HipCheckErrorMod;
    }

    HIP_CHECK(hipStreamSynchronize(sDst));
    HIP_CHECK(hipStreamSynchronize(sSrc));

    HIP_CHECK(hipMemcpy(h_dst.data(), d_dst, n * sizeof(float), hipMemcpyDeviceToHost));

    expect_equal(h_src, h_dst);

    HIP_CHECK(hipStreamDestroy(sSrc));
    HIP_CHECK(hipStreamDestroy(sDst));

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipFree(d_src));

    HIP_CHECK(hipSetDevice(devDst));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_flag));
}

static void run_p2p_test_graph_parallel(int devSrc, int devDst, size_t n) {
    HIP_CHECK(hipSetDevice(devSrc));
    float* d_src = nullptr;
    HIP_CHECK(hipMalloc(&d_src, n * sizeof(float)));

    HIP_CHECK(hipSetDevice(devDst));
    float* d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_dst, n * sizeof(float)));

    FIDESlib::TimelineSemaphore* d_flag = nullptr;
    HIP_CHECK(hipMalloc(&d_flag, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)));

    std::vector<float> h_src(n), h_dst(n);
    init_host_data(h_src, 1.0f);

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), n * sizeof(float), hipMemcpyHostToDevice));

    uint32_t expectedValue = 1;

    HIP_CHECK(hipSetDevice(devSrc));
    hipStream_t sSrc;
    HIP_CHECK(hipStreamCreate(&sSrc));
    HIP_CHECK(hipSetDevice(devDst));
    hipStream_t sDst;
    HIP_CHECK(hipStreamCreate(&sDst));

#pragma omp parallel num_threads(2)
    {
        int j = omp_get_thread_num();

        if (j == 1) {

            HIP_CHECK(hipSetDevice(devSrc));

            HIP_CHECK(hipStreamBeginCapture(sSrc, hipStreamCaptureModeThreadLocal));

            HIP_CHECK(hipSetDevice(devSrc));

            if (0) {
                int threads = 256;
                int blocks = static_cast<int>((n + threads - 1) / threads);

                FIDESlib::p2p_transfer_1d<<<blocks, threads, 0, sSrc>>>(d_src, d_dst, n);
            } else {
                FIDESlib::transferKernel(d_src, d_dst, n, sSrc, devSrc, devDst);
            }
            HIP_CHECK(hipGetLastError());

            if (0) {
                FIDESlib::notify_kernel_hostpin<<<1, 32, 0, sSrc>>>(d_flag, expectedValue);
            } else {
                FIDESlib::notifyKernel(d_flag, expectedValue, sSrc);
            }
            HIP_CHECK(hipGetLastError());

            {
                hipGraph_t graph;
                HIP_CHECK(hipStreamEndCapture(sSrc, &graph));

                hipGraphExec_t exec;
                HIP_CHECK(hipGraphInstantiate(&exec, graph, NULL, NULL, 0));

                HIP_CHECK(hipGraphLaunch(exec, sSrc));
                HIP_CHECK(hipStreamSynchronize(sSrc));
                HIP_CHECK(hipGraphDestroy(graph));
                HIP_CHECK(hipGraphExecDestroy(exec));
                HIP_CHECK(hipStreamSynchronize(sSrc));
            }
        } else {
            HIP_CHECK(hipSetDevice(devDst));

            HIP_CHECK(hipStreamBeginCapture(sDst, hipStreamCaptureModeThreadLocal));

            if (0) {
                FIDESlib::hostpin_polling_kernel<<<1, 32, 0, sDst>>>(d_flag, expectedValue);
            } else {
                FIDESlib::pollingKernel(d_flag, expectedValue, sDst);
            }

            HIP_CHECK(hipGetLastError());

            {
                hipGraph_t graph;
                HIP_CHECK(hipStreamEndCapture(sDst, &graph));

                hipGraphExec_t exec;
                HIP_CHECK(hipGraphInstantiate(&exec, graph, NULL, NULL, 0));

                HIP_CHECK(hipGraphLaunch(exec, sDst));
                HIP_CHECK(hipStreamSynchronize(sDst));
                HIP_CHECK(hipGraphDestroy(graph));
                HIP_CHECK(hipGraphExecDestroy(exec));
                HIP_CHECK(hipStreamSynchronize(sDst));
            }
        }
    }

    HIP_CHECK(hipStreamSynchronize(sDst));
    HIP_CHECK(hipStreamSynchronize(sSrc));

    HIP_CHECK(hipMemcpy(h_dst.data(), d_dst, n * sizeof(float), hipMemcpyDeviceToHost));

    expect_equal(h_src, h_dst);

    HIP_CHECK(hipStreamDestroy(sSrc));
    HIP_CHECK(hipStreamDestroy(sDst));

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipFree(d_src));

    HIP_CHECK(hipSetDevice(devDst));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_flag));
}

TEST(P2PTransferTest, SingleGPU) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    ASSERT_GE(deviceCount, 1) << "Need at least 1 GPU";

    int dev = 0;
    size_t n = 1 << 20;

    run_p2p_test(dev, dev, n);
}

TEST(P2PTransferTest, SingleGPUGraph) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    ASSERT_GE(deviceCount, 1) << "Need at least 1 GPU";

    int dev = 0;
    size_t n = 1 << 20;

    run_p2p_test_graph(dev, dev, n);
}

TEST(P2PTransferTest, MultiGPUIfAvailable) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    if (deviceCount < 2) {
        GTEST_SKIP() << "Less than 2 GPUs; skipping multi-GPU test";
    }

    int devSrc = 0;
    int devDst = 1;

    int canAccessSrcToDst = 0, canAccessDstToSrc = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessSrcToDst, devSrc, devDst));
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessDstToSrc, devDst, devSrc));

    if (!canAccessSrcToDst || !canAccessDstToSrc) {
        GTEST_SKIP() << "P2P not available between GPU " << devSrc << " and GPU " << devDst << "; skipping";
    }

    std::cout << "\nEnabling P2P access..." << std::endl;
    safe_enable_p2p(devSrc, devDst);
    safe_enable_p2p(devDst, devSrc);

    size_t n = 1 << 20;
    run_p2p_test(devSrc, devDst, n);
}

TEST(P2PTransferTest, MultiGPUIfAvailableSingleGraph) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    if (deviceCount < 2) {
        GTEST_SKIP() << "Less than 2 GPUs; skipping multi-GPU test";
    }

    int devSrc = 0;
    int devDst = 1;

    int canAccessSrcToDst = 0, canAccessDstToSrc = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessSrcToDst, devSrc, devDst));
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessDstToSrc, devDst, devSrc));

    if (!canAccessSrcToDst || !canAccessDstToSrc) {
        GTEST_SKIP() << "P2P not available between GPU " << devSrc << " and GPU " << devDst << "; skipping";
    }

    std::cout << "\nEnabling P2P access..." << std::endl;
    safe_enable_p2p(devSrc, devDst);
    safe_enable_p2p(devDst, devSrc);

    size_t n = 1 << 20;
    run_p2p_test_graph(devSrc, devDst, n);
}

TEST(P2PTransferTest, MultiGPUIfAvailableParallelGraphs) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    if (deviceCount < 2) {
        GTEST_SKIP() << "Less than 2 GPUs; skipping multi-GPU test";
    }

    int devSrc = 0;
    int devDst = 1;

    int canAccessSrcToDst = 0, canAccessDstToSrc = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessSrcToDst, devSrc, devDst));
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessDstToSrc, devDst, devSrc));

    if (!canAccessSrcToDst || !canAccessDstToSrc) {
        GTEST_SKIP() << "P2P not available between GPU " << devSrc << " and GPU " << devDst << "; skipping";
    }

    std::cout << "\nEnabling P2P access..." << std::endl;
    safe_enable_p2p(devSrc, devDst);
    safe_enable_p2p(devDst, devSrc);

    size_t n = 1 << 20;
    run_p2p_test_graph_parallel(devSrc, devDst, n);
}

struct BenchmarkResult {
    double transfer_size_mb;
    int num_blocks;
    double bandwidth_gb_s;
    double gpu_time_ms;
    double host_time_ms;
    double gpu_only_overhead_us;
    bool is_p2p;
};

std::vector<BenchmarkResult> benchmark_results;

static void benchmark_p2p_transfer(int devSrc, int devDst, size_t num_elements, int num_blocks, bool is_p2p, BenchmarkResult* result_) {
    BenchmarkResult& result = *result_;
    result.transfer_size_mb = ((double)num_elements * sizeof(float)) / (1024 * 1024);
    result.num_blocks = num_blocks;
    result.is_p2p = is_p2p;

    HIP_CHECK(hipSetDevice(devSrc));
    float* d_src = nullptr;
    HIP_CHECK(hipMalloc(&d_src, num_elements * sizeof(float)));

    HIP_CHECK(hipSetDevice(devDst));
    float* d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_dst, num_elements * sizeof(float)));

    uint32_t* d_flag = nullptr;
    HIP_CHECK(hipMalloc(&d_flag, sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)));

    std::vector<float> h_src(num_elements);
    for (size_t i = 0; i < num_elements; ++i) {
        h_src[i] = static_cast<float>(i) * 0.001f;
    }

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipMemcpy(d_src, h_src.data(), num_elements * sizeof(float), hipMemcpyHostToDevice));

    hipEvent_t e_transfer_start, e_transfer_end, e_notify_end, e_poll_end;
    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipEventCreate(&e_transfer_start));
    HIP_CHECK(hipEventCreate(&e_transfer_end));

    HIP_CHECK(hipEventCreate(&e_notify_end));
    HIP_CHECK(hipSetDevice(devDst));
    HIP_CHECK(hipEventCreate(&e_poll_end));

    {
        HIP_CHECK(hipSetDevice(devSrc));
        hipStream_t sSrc;
        HIP_CHECK(hipStreamCreate(&sSrc));

        int threads = 128;
        FIDESlib::p2p_transfer_1d<<<num_blocks, threads, 0, sSrc>>>(d_src, d_dst, num_elements);
        FIDESlib::notify_kernel<<<1, 32, 0, sSrc>>>(d_flag, 1);

        HIP_CHECK(hipSetDevice(devDst));
        hipStream_t sDst;
        HIP_CHECK(hipStreamCreate(&sDst));
        FIDESlib::p2p_polling_kernel<<<1, 32, 0, sDst>>>(d_flag, 1);
        HIP_CHECK(hipStreamSynchronize(sDst));

        HIP_CHECK(hipStreamDestroy(sSrc));
        HIP_CHECK(hipStreamDestroy(sDst));
        HIP_CHECK(hipSetDevice(devDst));
        HIP_CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)));
    }

    const int num_iterations = 10;
    std::vector<float> gpu_times, host_times;

    HIP_CHECK(hipSetDevice(devSrc));
    hipStream_t sSrc;
    HIP_CHECK(hipStreamCreate(&sSrc));
    HIP_CHECK(hipSetDevice(devDst));
    hipStream_t sDst;
    HIP_CHECK(hipStreamCreate(&sDst));
    for (int iter = 0; iter < num_iterations; ++iter) {
        HIP_CHECK(hipSetDevice(devDst));
        HIP_CHECK(hipMemset(d_flag, 0, sizeof(uint32_t)));

        auto t_host_start = std::chrono::high_resolution_clock::now();

        HIP_CHECK(hipSetDevice(devSrc));

        HIP_CHECK(hipEventRecord(e_transfer_start, sSrc));

        int threads = 128;
        FIDESlib::p2p_transfer_1d<<<num_blocks, threads, 0, sSrc>>>(d_src, d_dst, num_elements);
        HIP_CHECK(hipGetLastError());

        HIP_CHECK(hipEventRecord(e_transfer_end, sSrc));

        uint32_t expected_value = iter + 1;
        FIDESlib::notify_kernel<<<1, 32, 0, sSrc>>>(d_flag, expected_value);
        HIP_CHECK(hipGetLastError());

        HIP_CHECK(hipEventRecord(e_notify_end, sSrc));

        HIP_CHECK(hipSetDevice(devDst));

        FIDESlib::p2p_polling_kernel<<<1, 32, 0, sDst>>>(d_flag, expected_value);
        HIP_CHECK(hipGetLastError());

        HIP_CHECK(hipEventRecord(e_poll_end, sDst));

        HIP_CHECK(hipStreamSynchronize(sDst));

        auto t_host_end = std::chrono::high_resolution_clock::now();
        double host_elapsed_ms = std::chrono::duration<double, std::milli>(t_host_end - t_host_start).count();

        float transfer_ms = 0.0f, notify_ms = 0.0f;

        HIP_CHECK(hipEventSynchronize(e_notify_end));
        HIP_CHECK(hipEventElapsedTime(&transfer_ms, e_transfer_start, e_transfer_end));
        HIP_CHECK(hipEventElapsedTime(&notify_ms, e_transfer_end, e_notify_end));

        float total_gpu_ms = transfer_ms + notify_ms;

        gpu_times.push_back(total_gpu_ms);
        host_times.push_back(host_elapsed_ms);
    }

    HIP_CHECK(hipEventDestroy(e_transfer_start));
    HIP_CHECK(hipEventDestroy(e_transfer_end));
    HIP_CHECK(hipEventDestroy(e_notify_end));
    HIP_CHECK(hipEventDestroy(e_poll_end));

    double avg_gpu_time_ms = 0.0;
    double avg_host_time_ms = 0.0;
    for (size_t i = 0; i < gpu_times.size(); ++i) {
        avg_gpu_time_ms += gpu_times[i];
        avg_host_time_ms += host_times[i];
    }
    avg_gpu_time_ms /= gpu_times.size();
    avg_host_time_ms /= host_times.size();

    double data_gb = (num_elements * sizeof(float)) / 1e9;
    result.bandwidth_gb_s = data_gb / (avg_gpu_time_ms / 1e3);
    result.gpu_time_ms = avg_gpu_time_ms;
    result.host_time_ms = avg_host_time_ms;
    result.gpu_only_overhead_us = (avg_host_time_ms - avg_gpu_time_ms) * 1000.0;

    HIP_CHECK(hipSetDevice(devSrc));
    HIP_CHECK(hipFree(d_src));

    HIP_CHECK(hipSetDevice(devDst));
    HIP_CHECK(hipFree(d_dst));
    HIP_CHECK(hipFree(d_flag));
}

TEST(P2PBenchmark, SingleGPUVariableBlocksAndSizes) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    ASSERT_GE(deviceCount, 1) << "Need at least 1 GPU";

    int dev = 0;
    HIP_CHECK(hipSetDevice(dev));

    std::vector<double> transfer_sizes_mb = { 0.001, 0.25, 0.5, 1, 10, 50, 100, 256, 512 };

    std::vector<int> block_counts = { 1, 2, 4, 8, 16, 32, 64, 128 };
    std::cout << "\n=== SINGLE GPU BENCHMARK (with CUDA Events) ===" << std::endl;
    std::cout << std::left << std::setw(15) << "Transfer(MB)" << std::setw(12) << "Blocks" << std::setw(18) << "Bandwidth(GB/s)" << std::setw(16)
              << "GPU Time(ms)" << std::setw(16) << "Host Time(ms)" << std::setw(18) << "Overhead(μs)" << std::endl;
    std::cout << std::string(95, '-') << std::endl;

    for (double size_mb : transfer_sizes_mb) {
        for (int blocks : block_counts) {
            size_t num_elements = (size_mb * 1024 * 1024) / sizeof(float);
            BenchmarkResult result;
            benchmark_p2p_transfer(dev, dev, num_elements, blocks, false, &result);

            std::cout << std::left << std::setw(15) << result.transfer_size_mb << std::setw(12) << result.num_blocks << std::setw(18) << std::fixed
                      << std::setprecision(4) << result.bandwidth_gb_s << std::setw(16) << result.gpu_time_ms << std::setw(16) << result.host_time_ms
                      << std::setw(18) << result.gpu_only_overhead_us << std::endl;

            benchmark_results.push_back(result);
        }
    }
}

TEST(P2PBenchmark, MultiGPUVariableBlocksAndSizes) {
    int deviceCount = 0;
    HIP_CHECK(hipGetDeviceCount(&deviceCount));
    if (deviceCount < 2) {
        GTEST_SKIP() << "Less than 2 GPUs; skipping multi-GPU benchmark";
    }

    int devSrc = 0;
    int devDst = 1;

    int canAccessSrcToDst = 0, canAccessDstToSrc = 0;
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessSrcToDst, devSrc, devDst));
    HIP_CHECK(hipDeviceCanAccessPeer(&canAccessDstToSrc, devDst, devSrc));

    if (!canAccessSrcToDst || !canAccessDstToSrc) {
        GTEST_SKIP() << "P2P not available between GPU " << devSrc << " and GPU " << devDst << "; skipping";
    }

    std::cout << "\nEnabling P2P access..." << std::endl;
    safe_enable_p2p(devSrc, devDst);
    safe_enable_p2p(devDst, devSrc);

    std::vector<double> transfer_sizes_mb = { 0.001, 0.25, 0.5, 1, 10, 50, 100, 256, 512 };
    std::vector<int> block_counts = { 1, 2, 4, 8, 16, 32, 64, 128 };

    std::cout << "\n=== MULTI-GPU P2P BENCHMARK (with CUDA Events) ===" << std::endl;
    std::cout << std::left << std::setw(15) << "Transfer(MB)" << std::setw(12) << "Blocks" << std::setw(18) << "Bandwidth(GB/s)" << std::setw(16)
              << "GPU Time(ms)" << std::setw(16) << "Host Time(ms)" << std::setw(18) << "Overhead(μs)" << std::endl;
    std::cout << std::string(95, '-') << std::endl;

    for (double size_mb : transfer_sizes_mb) {
        for (int blocks : block_counts) {
            size_t num_elements = (size_mb * 1024 * 1024) / sizeof(float);
            BenchmarkResult result;
            benchmark_p2p_transfer(devSrc, devDst, num_elements, blocks, false, &result);

            std::cout << std::left << std::setw(15) << result.transfer_size_mb << std::setw(12) << result.num_blocks << std::setw(18) << std::fixed
                      << std::setprecision(4) << result.bandwidth_gb_s << std::setw(16) << result.gpu_time_ms << std::setw(16) << result.host_time_ms
                      << std::setw(18) << result.gpu_only_overhead_us << std::endl;

            benchmark_results.push_back(result);
        }
    }
}

TEST(APIbench, APIbenchmark) {
    FIDESlib::Stream s1, s2;
    s1.init();
    s2.init();

    int chunk_size = 1;

    bool SINGLE_STREAM = false;
    bool SINGLE_ALLOC = false;
    for (int total_size = 1; total_size <= 64 * 1024; total_size *= 2) {
        std::vector<FIDESlib::Stream> chunks_(total_size);
        std::vector<char*> chunks(total_size);

        for (int i = 0; i < total_size; ++i) {
            chunks_[SINGLE_STREAM ? 0 : i].init();
        }

        for (int i = 0; i < total_size; ++i) {
            if (i > 0 && SINGLE_ALLOC)
                continue;
            std::ignore = hipMallocAsync(&chunks[i], chunk_size * 1024, s1.ptr());

            std::vector<char> mem(chunk_size, 0);

            std::ignore = hipMemcpyAsync(chunks[i], mem.data(), chunk_size * 1024, hipMemcpyDefault, s1.ptr());
        }

        std::ignore = hipDeviceSynchronize();
        auto start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < 10000; ++i) {
            int sel = rand() % total_size;
            chunks_[SINGLE_STREAM ? 0 : sel].wait(s1);
            FIDESlib::dummy_kernel<<<32, 32, 0, chunks_[SINGLE_STREAM ? 0 : sel].ptr()>>>();
            s1.wait(chunks_[SINGLE_STREAM ? 0 : sel]);
            FIDESlib::dummy_kernel<<<32, 32, 0, s1.ptr()>>>();
        }
        auto end = std::chrono::high_resolution_clock::now();
        auto elapsed = std::chrono::duration_cast<std::chrono::duration<double>>(end - start);
        std::cout << total_size << " " << elapsed.count() << std::endl;
        for (int i = 0; i < total_size; ++i) {
            if (i > 0 && SINGLE_ALLOC)
                continue;
            std::ignore = hipFreeAsync(chunks[i], s1.ptr());

        }
        std::ignore = hipDeviceSynchronize();
    }
}

class BenchmarkEnvironment : public ::testing::Environment {
  public:
    void TearDown() override {
        std::ofstream csv("p2p_benchmark_results.csv");
        csv << "transfer_size_mb,num_blocks,bandwidth_gb_s,gpu_time_ms,"
               "host_time_ms,overhead_us,is_p2p"
            << std::endl;

        for (const auto& result : benchmark_results) {
            csv << result.transfer_size_mb << "," << result.num_blocks << "," << std::fixed << std::setprecision(6) << result.bandwidth_gb_s << ","
                << result.gpu_time_ms << "," << result.host_time_ms << "," << result.gpu_only_overhead_us << "," << (result.is_p2p ? 1 : 0) << std::endl;
        }
        csv.close();

        std::cout << "\nResults written to: p2p_benchmark_results.csv" << std::endl;
    }
};
