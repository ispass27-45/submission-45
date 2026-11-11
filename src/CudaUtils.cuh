#ifndef FIDESLIB_CUDAUTILS_CUH
#define FIDESLIB_CUDAUTILS_CUH

#include "Graphs.cuh"
#include <atomic>
#include <execinfo.h>
#include <functional>
#include <hip/hip_runtime.h>
#include <map>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef __HIP_PLATFORM_AMD__
#define __grid_constant__
#endif

namespace FIDESlib {
void initGPUprop();
int GetTargetThreads(int id);

enum NVTX_CATEGORIES { NONE, LIFETIME, FUNCTION };

void HipNvtxStart(const char* msg, NVTX_CATEGORIES cat = FUNCTION, int val = 0);
void HipNvtxStop(const char* msg = "", NVTX_CATEGORIES cat = FUNCTION);

using NvtxLifetimeBytesProvider = std::function<uint64_t()>;
void HipNvtxLifetimeRegisterBytes(const std::string& msg, const void* obj, const NvtxLifetimeBytesProvider& getter, const std::string& component = "");
void HipNvtxLifetimeUnregisterBytes(const std::string& msg, const void* obj, const std::string& component = "");
void HipNvtxLifetimeRefresh(const std::string& msg);
std::string HipNvtxFormatBytes(uint64_t bytes);

class HipNvtxRange {
    const char* const msg;
    const NVTX_CATEGORIES cat;
    bool valid = true;

  public:
    explicit HipNvtxRange(const char* msg, NVTX_CATEGORIES cat = FUNCTION, int val = 0) : msg(msg), cat(cat) {
        HipNvtxStart(msg, cat, val);
    }

    HipNvtxRange(HipNvtxRange&& r) noexcept : msg(r.msg), cat(r.cat) {
        this->valid = r.valid;
        r.valid = false;
    }

    ~HipNvtxRange() {
        if (valid)
            HipNvtxStop(msg, cat);
    }
};

int getNumDevices();

void bindHostToDevices(const std::vector<int>& devs);

void HipHostSync();

inline void breakpoint() {
}

#define HipCheckErrorMod                                                                    \
    do {                                                                                    \
        if (!FIDESlib::graphs::building())           \
            std::ignore = hipDeviceSynchronize();                                           \
        hipError_t e = hipGetLastError();                                                   \
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {                     \
                                                                                            \
            printf("Cuda failure %s:%d: '%s'\n", __FILE__, __LINE__, hipGetErrorString(e)); \
            FIDESlib::breakpoint();                                                         \
            exit(0);                                                                        \
        }                                                                                   \
    } while (0)

#define HipCheckErrorModMGPU                                                                \
    do {                                                                                    \
        hipStreamSynchronize(0);                                                            \
        hipError_t e = hipGetLastError();                                                   \
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {                     \
            printf("Cuda failure %s:%d: '%s'\n", __FILE__, __LINE__, hipGetErrorString(e)); \
            FIDESlib::breakpoint();                                                         \
            exit(0);                                                                        \
        }                                                                                   \
    } while (0)

#define HIP_CHECK(cmd)                                                                     \
    do {                                                                                   \
        hipError_t e = cmd;                                                                \
        if (e != hipSuccess) {                                                             \
            printf("HIP failure %s:%d: '%s'\n", __FILE__, __LINE__, hipGetErrorString(e)); \
            FIDESlib::breakpoint();                                                        \
            exit(0);                                                                       \
        }                                                                                  \
    } while (0)

#define HipCheckErrorModNoSync                                                                                 \
    do {                                                                                                       \
                                                                                     \
        hipError_t e = hipGetLastError();                                                                      \
        if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled && e != hipErrorGraphExecUpdateFailure) { \
            void* array[10];                                                                                   \
            size_t size;                                                                                       \
            size = backtrace(array, 10);                                                                       \
            backtrace_symbols_fd(array, size, STDERR_FILENO);                                                  \
            printf("Cuda failure %s:%d: '%s'\n", __FILE__, __LINE__, hipGetErrorString(e));                    \
            FIDESlib::breakpoint();                                                                            \
            exit(0);                                                                                           \
        }                                                                                                      \
    } while (0)

#define NCCLCHECK(cmd)                                                                              \
    do {                                                                                            \
        ncclResult_t res = cmd;                                                                     \
        if (res != ncclSuccess) {                                                                   \
            printf("Failed, NCCL error %s:%d '%s'\n", __FILE__, __LINE__, ncclGetErrorString(res)); \
            exit(EXIT_FAILURE);                                                                     \
        }                                                                                           \
    } while (0)

class Event;

extern std::map<void*, int> free;

void stream_clock_work(hipStream_t s);

void stream_clock_barrier();

void stream_clock_forget(hipEvent_t ev);

void stream_capture_begin(hipStream_t origin);
void stream_capture_end();

struct CaptureSync {
    uint64_t* mem = nullptr;
    std::atomic<int> next{ 0 };
    uint64_t gen = 0;
};

void stream_capture_sync(CaptureSync& sync, hipStream_t origin);

void stream_capture_join();

int chain_sync_nodes(hipGraph_t graph, const std::vector<hipGraphNode_t>& seq);

int chain_graph(hipGraph_t graph);

int stream_capture_order_syncs(hipGraph_t graph);

void capture_note_record(hipEvent_t ev, hipStream_t s);
void capture_note_wait(hipStream_t waiter, hipEvent_t ev, unsigned int flags);
void free_capture_sync(CaptureSync& sync);

void stream_build_sync(std::vector<CaptureSync>& syncs, const std::vector<int>& devices);
void stream_build_sync_end(const std::vector<int>& devices);
void stream_sync_bump(CaptureSync& sync);

void stream_publish_snapshot();
uint64_t stream_capture_epoch();

void stream_epoch_advance();

void stream_order(hipStream_t waiter, hipStream_t src, hipEvent_t ev, bool recorded = false);
void stream_record(hipEvent_t ev, hipStream_t s);

void ccl_before(hipStream_t s);
void ccl_after(hipStream_t s);

class Stream {
  private:
    hipStream_t ptr_ = nullptr;

  public:
    hipEvent_t ev = nullptr;
    bool updated = false;
    uint64_t ev_epoch = 0;
    uint64_t* snap = nullptr;
    uint64_t snap_gen = 0;
    int dev = -1;

    void init(int priority = 0);

    hipStream_t ptr() {
        updated = false;
        stream_clock_work(ptr_);
        if (graphs::building())
            graphs::noteStream(this, ptr_);
        return ptr_;
    }

    hipStream_t handle() const {
        return ptr_;
    }

    void initDefault();

    void wait(Stream& s, bool external = false);
    void wait(hipStream_t s);

    Stream();

    Stream(Stream& s) = delete;

    Stream(const Stream& s) = delete;

    Stream& operator=(const Stream&) = delete;

    Stream(Stream&& s) noexcept;

    ~Stream();

    void record(bool external = false);

    void wait_recorded(const Stream& s);

    void capture_begin();

    void capture_end();
};

template <bool capture> void run_in_graph(hipGraphExec_t& exec, Stream& s, std::function<void()> run);

void* GPUmalloc(int id, int bytes, hipStream_t stream, bool cache = false);
void GPUfree(void* ptr, int id, int bytes, hipStream_t stream, bool cache = false);
}
#endif
