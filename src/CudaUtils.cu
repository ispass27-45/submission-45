#include "CudaUtils.cuh"
#include <cassert>
#include <dlfcn.h>
#include <mutex>
#include <cstdio>
#include <list>
#include <set>
#include <string>
#include <thread>

#include <iostream>
#include <roctracer/roctx.h>

#include "CKKS/Context.cuh"
#define DISABLE_STREAMS false

#include <hip/hip_runtime.h>

#include <dirent.h>
#include <fstream>
#include <mutex>
#include <omp.h>
#include <sched.h>
#include <set>
#include <sstream>
#include <sys/syscall.h>
#include <unordered_map>
#include <vector>

namespace FIDESlib::CKKS {
extern bool GRAPH_CAPTURE;
}

namespace FIDESlib {

extern std::vector<hipDeviceProp_t> GPUprop;

void HipNvtxStart(const char* msg, NVTX_CATEGORIES cat, int val) {
    roctxRangePush(msg);
}

void HipNvtxStop(const char* msg, NVTX_CATEGORIES cat) {
    roctxRangePop();
}

void HipNvtxLifetimeRegisterBytes(const std::string&, const void*, const NvtxLifetimeBytesProvider&, const std::string&) {
}

void HipNvtxLifetimeUnregisterBytes(const std::string&, const void*, const std::string&) {
}

void HipNvtxLifetimeRefresh(const std::string&) {
}

std::string HipNvtxFormatBytes(uint64_t bytes) {
    return std::to_string(bytes) + " B";
}

int getNumDevices() {
    int d;
    HIP_CHECK(hipGetDeviceCount(&d));
    return d;
};

static bool readCpuList(const std::string& file, cpu_set_t& cpus) {
    std::string list, range;
    std::getline(std::ifstream(file), list);
    CPU_ZERO(&cpus);
    for (std::stringstream ss(list); std::getline(ss, range, ',');) {
        int a, b;
        const int n = sscanf(range.c_str(), "%d-%d", &a, &b);
        for (int i = a; n >= 1 && i <= (n == 2 ? b : a); ++i)
            CPU_SET(i, &cpus);
    }
    return CPU_COUNT(&cpus) > 0;
}

static bool pciCpus(std::string bus, cpu_set_t& cpus) {
    for (char& c : bus)
        c = tolower(c);
    int node = -1;
    std::ifstream("/sys/bus/pci/devices/" + bus + "/numa_node") >> node;
    if (node < 0)
        return false;
    return readCpuList("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist", cpus);
}

static bool deviceCpus(int dev, cpu_set_t& cpus) {
    char bus[64];
    return hipDeviceGetPCIBusId(bus, sizeof bus, dev) == hipSuccess && pciCpus(bus, cpus);
}

static cpu_set_t deviceIrqCpus(int dev) {
    cpu_set_t out;
    CPU_ZERO(&out);
    char bus[64];
    if (hipDeviceGetPCIBusId(bus, sizeof bus, dev) != hipSuccess)
        return out;
    std::string b(bus);
    for (char& c : b)
        c = tolower(c);
    if (DIR* d = opendir(("/sys/bus/pci/devices/" + b + "/msi_irqs").c_str())) {
        while (dirent* e = readdir(d)) {
            cpu_set_t irq, smt;
            if (e->d_name[0] == '.' || !readCpuList(std::string("/proc/irq/") + e->d_name + "/effective_affinity_list", irq) || CPU_COUNT(&irq) != 1)
                continue;
            for (int i = 0; i < CPU_SETSIZE; ++i)
                if (CPU_ISSET(i, &irq)) {
                    if (readCpuList("/sys/devices/system/cpu/cpu" + std::to_string(i) + "/topology/thread_siblings_list", smt))
                        CPU_OR(&out, &out, &smt);
                    else
                        CPU_SET(i, &out);
                }
        }
        closedir(d);
    }
    return out;
}

static bool firstDeviceBus(std::string& bus) {
    std::vector<std::string> gpus;
    for (int n = 0;; ++n) {
        const std::string p = "/sys/class/kfd/kfd/topology/nodes/" + std::to_string(n);
        long id = 0, loc = -1, domain = 0, v;
        if (!(std::ifstream(p + "/gpu_id") >> id))
            break;
        std::ifstream props(p + "/properties");
        for (std::string k; props >> k >> v;) {
            if (k == "location_id")
                loc = v;
            else if (k == "domain")
                domain = v;
        }
        if (id == 0 || loc < 0)
            continue;
        char b[32];
        snprintf(b, sizeof b, "%04lx:%02lx:%02lx.%lx", domain, loc >> 8, (loc >> 3) & 0x1f, loc & 7);
        gpus.push_back(b);
    }
    const char* hip = getenv("HIP_VISIBLE_DEVICES");
    const char* rocr = getenv("ROCR_VISIBLE_DEVICES");
    for (const char* list : { rocr, hip ? hip : getenv("HIP_VISIBLE_DEVICES") }) {
        if (!list || !*list)
            continue;
        std::vector<std::string> visible;
        std::string item;
        for (std::stringstream ss(list); std::getline(ss, item, ',');) {
            char* end;
            const long i = strtol(item.c_str(), &end, 10);
            if (*end || i < 0 || i >= (long)gpus.size())
                return false;
            visible.push_back(gpus[i]);
        }
        gpus = visible;
    }
    if (gpus.empty())
        return false;
    bus = gpus[0];
    return true;
}

static bool bindingAllowed() {
    static const bool allowed = [] {
        const char* env = getenv("FIDESLIB_NUMA");
        cpu_set_t m;
        return !(env && std::string(env) == "off") && sched_getaffinity(0, sizeof m, &m) == 0 && CPU_COUNT(&m) == sysconf(_SC_NPROCESSORS_ONLN);
    }();
    return allowed;
}

__attribute__((constructor)) static void bindHostAtLoad() {
    std::string bus;
    cpu_set_t cpus;
    if (bindingAllowed() && firstDeviceBus(bus) && pciCpus(bus, cpus))
        sched_setaffinity(0, sizeof cpus, &cpus);
}

__attribute__((constructor)) static void shortOpenMPSpinAtLoad() {
    if (!getenv("KMP_BLOCKTIME") && !getenv("OMP_WAIT_POLICY"))
        setenv("KMP_BLOCKTIME", "1", 0);
}

static cpu_set_t sharedCacheCpus(const cpu_set_t& node) {
    int first = 0;
    while (first < CPU_SETSIZE && !CPU_ISSET(first, &node))
        ++first;
    cpu_set_t l3;
    for (int i = 0;; ++i) {
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(first) + "/cache/index" + std::to_string(i);
        int level = 0;
        if (!(std::ifstream(dir + "/level") >> level))
            break;
        if (level == 3 && readCpuList(dir + "/shared_cpu_list", l3)) {
            CPU_AND(&l3, &l3, &node);
            if (CPU_COUNT(&l3) > 0)
                return l3;
        }
    }
    return node;
}

void bindHostToDevices(const std::vector<int>& devs) {
    if (devs.empty() || !bindingAllowed())
        return;

    std::vector<cpu_set_t> cpus(devs.size());
    for (size_t k = 0; k < devs.size(); ++k) {
        if (!deviceCpus(devs[k], cpus[k]))
            return;

        cpu_set_t rest = cpus[k], irq = deviceIrqCpus(devs[k]);
        for (int i = 0; i < CPU_SETSIZE; ++i)
            if (CPU_ISSET(i, &irq))
                CPU_CLR(i, &rest);
        cpus[k] = sharedCacheCpus(CPU_COUNT(&rest) > 0 ? rest : cpus[k]);
    }

    std::set<long> workers;
    std::mutex m;
#pragma omp parallel
    if (omp_get_thread_num() != 0) {
        std::lock_guard l(m);
        workers.insert(syscall(SYS_gettid));
    }
    if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d)) {
            const long tid = atol(e->d_name);
            if (tid > 0 && !workers.contains(tid))
                sched_setaffinity(tid, sizeof cpus[0], &cpus[0]);
        }
        closedir(d);
    }
#pragma omp parallel num_threads(devs.size())
    sched_setaffinity(0, sizeof cpu_set_t{}, &cpus[omp_get_thread_num()]);
}

namespace {

struct CaptureTree {
    hipStream_t origin = nullptr;
    hipEvent_t origin_ev = nullptr;
    std::unordered_map<hipStream_t, hipStream_t> parent;
    std::unordered_map<hipStream_t, std::vector<hipStream_t>> children;

    bool in_capture(hipStream_t s) const {
        return s == origin || parent.count(s);
    }

    bool reaches(hipStream_t from, hipStream_t to) const {
        std::vector<hipStream_t> todo{ from };
        std::unordered_map<hipStream_t, bool> seen;
        while (!todo.empty()) {
            hipStream_t s = todo.back();
            todo.pop_back();
            if (s == to)
                return true;
            if (seen[s])
                continue;
            seen[s] = true;
            auto it = children.find(s);
            if (it != children.end())
                todo.insert(todo.end(), it->second.begin(), it->second.end());
        }
        return false;
    }

    void link(hipStream_t waiter, hipStream_t src) {
        if (waiter == origin)
            return;
        auto p = parent.find(src);
        if (p != parent.end() && p->second == waiter)
            return;
        parent[waiter] = src;
        auto& c = children[src];
        if (std::find(c.begin(), c.end(), waiter) == c.end())
            c.push_back(waiter);
    }
};

thread_local CaptureTree capture_tree;

void capture_aware_wait(hipStream_t waiter, hipEvent_t ev, hipStream_t src, unsigned int flags) {
    auto& t = capture_tree;
    if (t.origin == nullptr || flags != hipEventWaitDefault || !t.in_capture(src)) {
        HIP_CHECK(hipStreamWaitEvent(waiter, ev, flags));
        return;
    }
    const bool joins_parent = t.parent.count(src) && t.parent.at(src) == waiter;
    if (waiter != t.origin && !joins_parent && t.reaches(waiter, src)) {
        HIP_CHECK(hipStreamWaitEvent(t.origin, ev, flags));
        HIP_CHECK(hipEventRecord(t.origin_ev, t.origin));
        t.link(waiter, t.origin);
        HIP_CHECK(hipStreamWaitEvent(waiter, t.origin_ev, flags));
        return;
    }
    t.link(waiter, src);
    HIP_CHECK(hipStreamWaitEvent(waiter, ev, flags));
}

}

void stream_capture_begin(hipStream_t origin) {
    auto& t = capture_tree;
    t.parent.clear();
    t.children.clear();
    t.origin = origin;
    if (t.origin_ev == nullptr)
        HIP_CHECK(hipEventCreateWithFlags(&t.origin_ev, hipEventDisableTiming));
}

void stream_capture_end() {
    auto& t = capture_tree;
    t.origin = nullptr;
    t.parent.clear();
    t.children.clear();
}

namespace {
std::mutex ccl_mu;
hipEvent_t ccl_last[MAXD] = {};
}

void ccl_before(hipStream_t s) {
    int d;
    HIP_CHECK(hipStreamGetDevice(s, &d));
    std::lock_guard<std::mutex> g(ccl_mu);
    if (ccl_last[d]) {
        HIP_CHECK(hipStreamWaitEvent(s, ccl_last[d], 0));
        stream_clock_work(s);
    }
}

void ccl_after(hipStream_t s) {
    int d;
    HIP_CHECK(hipStreamGetDevice(s, &d));
    std::lock_guard<std::mutex> g(ccl_mu);
    if (!ccl_last[d]) {
        int cur;
        HIP_CHECK(hipGetDevice(&cur));
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipEventCreateWithFlags(&ccl_last[d], hipEventDisableTiming));
        HIP_CHECK(hipSetDevice(cur));
    }
    HIP_CHECK(hipEventRecord(ccl_last[d], s));
}

void HipHostSync() {
    HIP_CHECK(hipDeviceSynchronize());
}

template <bool capture> void run_in_graph(hipGraphExec_t& exec, Stream& s, std::function<void()> run) {
    hipGraph_t graph;
    if constexpr (capture) {
        HIP_CHECK(hipStreamBeginCapture(s.ptr(), hipStreamCaptureModeRelaxed));
        stream_capture_begin(s.ptr());
        HipCheckErrorModNoSync;
    }
    run();
    if constexpr (capture) {
        HIP_CHECK(hipStreamEndCapture(s.ptr(), &graph));
        stream_capture_end();
        if (!exec) {
            HIP_CHECK(hipGraphInstantiateWithFlags(&exec, graph, hipGraphInstantiateFlagUseNodePriority));

        } else {
            if (hipGraphExecUpdate(exec, graph, NULL, NULL) != hipSuccess) {
                HipCheckErrorModNoSync;

                HIP_CHECK(hipGraphExecDestroy(exec));
                HIP_CHECK(hipGraphInstantiateWithFlags(&exec, graph, hipGraphInstantiateFlagUseNodePriority));

                HipCheckErrorModNoSync;
            }
        }
        HIP_CHECK(hipGraphDestroy(graph));
        HIP_CHECK(hipGraphLaunch(exec, s.ptr()));
    }
}

template void run_in_graph<false>(hipGraphExec_t& exec, Stream& s, std::function<void()> run);

template void run_in_graph<true>(hipGraphExec_t& exec, Stream& s, std::function<void()> run);

void Stream::capture_begin() {
    HipCheckErrorMod;
    std::cout << "Hello capture" << std::endl;
    hipStreamCaptureStatus cap;
    HIP_CHECK(hipStreamIsCapturing(ptr(), &cap));

    HipCheckErrorMod;
    if (cap == hipStreamCaptureStatusNone) {
        std::cout << "None" << std::endl;
        HIP_CHECK(hipStreamBeginCapture(ptr(), hipStreamCaptureModeGlobal));
        stream_capture_begin(ptr());
    } else if (cap == hipStreamCaptureStatusActive) {
        std::cout << "Fail: activo" << std::endl;
    } else if (cap == hipStreamCaptureStatusInvalidated) {
        std::cout << "Fail: invalidado" << std::endl;
    } else {
        std::cout << "Fail" << std::endl;
    }
    HipCheckErrorMod;
}

void Stream::capture_end() {
    hipGraph_t graph;
    HIP_CHECK(hipStreamEndCapture(ptr(), &graph));
    stream_capture_end();
    HipCheckErrorMod;
    hipGraphExec_t graphExec;
    HIP_CHECK(hipGraphInstantiate(&graphExec, graph, nullptr, nullptr, 0));
    HipCheckErrorMod;
    HIP_CHECK(hipGraphDestroy(graph));
    HipCheckErrorMod;
    HIP_CHECK(hipGraphLaunch(graphExec, 0));
    HIP_CHECK(hipGraphExecDestroy(graphExec));

    HIP_CHECK(hipStreamSynchronize(0));
}

namespace {
std::atomic<uint64_t> stream_barriers{ 0 };

struct StreamClocks {
    std::mutex mu;
    std::unordered_map<hipStream_t, int> index;
    std::vector<std::vector<uint64_t>> clock;
    std::unordered_map<hipEvent_t, std::vector<uint64_t>> recorded;
    std::vector<std::thread::id> owner;
    std::vector<uint64_t> owner_barrier;
    std::vector<bool> shared;

    int idx(hipStream_t s) {
        auto it = index.find(s);
        if (it != index.end())
            return it->second;
        const int n = static_cast<int>(clock.size());
        index.emplace(s, n);
        for (auto& c : clock)
            c.resize(n + 1, 0);
        clock.emplace_back(n + 1, 0);
        owner.emplace_back(std::this_thread::get_id());
        owner_barrier.push_back(~0ull);
        shared.push_back(false);
        return n;
    }

    void use(int q) {
        const uint64_t now = omp_in_parallel() ? stream_barriers.load() : ~0ull;
        if (owner[q] != std::this_thread::get_id()) {
            if (now != ~0ull && now == owner_barrier[q])
                shared[q] = true;
            owner[q] = std::this_thread::get_id();
        }
        owner_barrier[q] = now;
    }

    bool covers(int w, const std::vector<uint64_t>& snap) const {
        const auto& mine = clock[w];
        for (size_t t = 0; t < snap.size(); ++t)
            if (snap[t] > mine[t])
                return false;
        return true;
    }

    void merge(int w, const std::vector<uint64_t>& snap) {
        auto& mine = clock[w];
        for (size_t t = 0; t < snap.size(); ++t)
            mine[t] = std::max(mine[t], snap[t]);
    }
};

StreamClocks& clocks() {
    static StreamClocks* c = new StreamClocks;
    return *c;
}

bool skip_redundant_waits() {
    static const bool on = !CKKS::GRAPH_CAPTURE;
    return on;
}
}

void stream_clock_barrier() {
    stream_barriers.fetch_add(1);
}

void stream_clock_work(hipStream_t s) {
    if (s == nullptr || !skip_redundant_waits())
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    const int q = c.idx(s);
    c.use(q);
    ++c.clock[q][q];
}

void stream_clock_forget(hipEvent_t ev) {
    if (ev == nullptr || !skip_redundant_waits())
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    c.recorded.erase(ev);
}

namespace {

void clock_record(hipEvent_t ev, hipStream_t s) {
    if (s == nullptr || !skip_redundant_waits())
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    const int q = c.idx(s);
    c.use(q);
    if (c.shared[q])
        c.recorded.erase(ev);
    else
        c.recorded[ev] = c.clock[q];
}

void clock_waited(hipStream_t waiter, hipEvent_t ev) {
    if (waiter == nullptr || !skip_redundant_waits())
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    const int w = c.idx(waiter);
    auto it = c.recorded.find(ev);
    if (it != c.recorded.end())
        c.merge(w, it->second);
    else
        ++c.clock[w][w];
}

bool clock_stale(hipEvent_t ev, hipStream_t s) {
    if (s == nullptr || !skip_redundant_waits())
        return false;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    auto it = c.recorded.find(ev);
    if (it == c.recorded.end())
        return false;
    const int q = c.idx(s);
    const auto& now = c.clock[q];
    for (size_t t = 0; t < now.size(); ++t)
        if (static_cast<int>(t) != q && now[t] > (t < it->second.size() ? it->second[t] : 0))
            return true;
    return false;
}

bool clock_redundant(hipStream_t waiter, hipStream_t src, hipEvent_t src_ev, bool src_updated) {
    if (waiter == nullptr || !skip_redundant_waits())
        return false;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    const int w = c.idx(waiter);
    const int q = c.idx(src);
    if (c.shared[q])
        return false;
    if (!src_updated)
        return c.covers(w, c.clock[q]);
    auto it = c.recorded.find(src_ev);
    return it != c.recorded.end() && c.covers(w, it->second);
}
}

void Stream::record(bool external) {

    HipCheckErrorModNoSync;
#if !DISABLE_STREAMS

    assert(ptr_ != nullptr);
    assert(ev != nullptr);
    HIP_CHECK(hipEventRecordWithFlags(ev, ptr_, external ? hipEventRecordExternal : hipEventRecordDefault));
    updated = true;
    clock_record(ev, ptr_);
#endif
}

void Stream::wait_recorded(const Stream& s) {
    if (ptr_ == 0 || s.ptr_ == 0 || ptr_ == s.ptr_)
        return;
#if !DISABLE_STREAMS

    if (clock_redundant(ptr_, s.ptr_, s.ev, true))
        return;
    capture_aware_wait(ptr_, s.ev, s.ptr_, hipEventWaitDefault);

    stream_clock_work(ptr_);
    this->updated = false;
#endif
}

void Stream::wait(Stream& s, bool external) {
#if !DISABLE_STREAMS

    if (ptr_ == 0)
        return;
    if (s.ptr_ == 0 || ptr_ == s.ptr_) {
        updated = false;
        return;
    }

    assert(s.ev != nullptr);
    if (s.updated && clock_stale(s.ev, s.ptr_))
        s.updated = false;
    if (!external && clock_redundant(ptr_, s.ptr_, s.ev, s.updated))
        return;
    if (!s.updated) {
        assert(!external);
        HipCheckErrorModNoSync;
        HIP_CHECK(hipEventRecordWithFlags(s.ev, s.ptr_, hipEventRecordDefault));
        s.updated = true;
        clock_record(s.ev, s.ptr_);
        HipCheckErrorModNoSync;
    }
    HipCheckErrorModNoSync;
    capture_aware_wait(ptr_, s.ev, s.ptr_, external ? hipEventWaitExternal : hipEventWaitDefault);
    clock_waited(ptr_, s.ev);
    this->updated = false;
#endif
    HipCheckErrorModNoSync;
}

void Stream::wait(hipStream_t s) {
#if !DISABLE_STREAMS

    if (ptr_ == 0)
        return;
    if (s == 0 || s == ptr_) {
        updated = false;
        return;
    }
    assert(ptr_ != nullptr);
    assert(ev != nullptr);
    HipCheckErrorModNoSync;
    HIP_CHECK(hipEventRecordWithFlags(ev, s, hipEventRecordDefault));
    stream_clock_forget(ev);
    updated = false;
    HipCheckErrorModNoSync;

    HipCheckErrorModNoSync;
    capture_aware_wait(ptr_, ev, s, hipEventWaitDefault);
    stream_clock_work(ptr_);
#endif
    HipCheckErrorModNoSync;
}

int low = -1;
int high = -1;

constexpr int POOL_SIZE = 37;
hipStream_t stream_pool[MAXG][POOL_SIZE];

bool initPool() {
    int devs;
    HIP_CHECK(hipGetDeviceCount(&devs));
    for (int j = 0; j < devs; j++) {
        HIP_CHECK(hipSetDevice(j));
        for (int i = 0; i < POOL_SIZE; ++i) {
            HIP_CHECK(hipStreamCreateWithFlags(&stream_pool[j][i], 0));
        }
    }
    return true;
}

#define USEPOOL true
#if USEPOOL

bool poolInitialized() {
    static const bool initialized = initPool();
    return initialized;
}
#else
bool initialized = false;
#endif

void Stream::init(int priority) {
    static int assigner_idx[MAXD] = { 0 };
    if (ptr_) {

        stream_clock_forget(ev);
        HIP_CHECK(hipEventDestroy(ev));

        ptr_ = nullptr;
        ev = nullptr;
    }

#if !DISABLE_STREAMS
#if USEPOOL
    poolInitialized();
#endif
    if (high == -1) {
        HIP_CHECK(hipDeviceGetStreamPriorityRange(&low, &high));
    }

#if USEPOOL
    int dev;
    HIP_CHECK(hipGetDevice(&dev));
    ptr_ = stream_pool[dev][assigner_idx[dev]];
    assigner_idx[dev] += 1;
    if (assigner_idx[dev] >= POOL_SIZE)
        assigner_idx[dev] -= POOL_SIZE;
#else
    HIP_CHECK(hipStreamCreateWithPriority(&ptr_, 0  , priority));

#endif

    HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
    stream_clock_forget(ev);

#else
    ptr_ = nullptr;
    ev = nullptr;
#endif

}

void Stream::initDefault() {
    ptr_ = 0;
    ev = nullptr;
    updated = true;
}

Stream::~Stream() {
    if (ptr_) {

        ptr_ = nullptr;
    }
    if (ev) {
        stream_clock_forget(ev);
        HIP_CHECK(hipEventDestroy(ev));
        ev = nullptr;
    }
}

Stream::Stream() = default;

Stream::Stream(Stream&& s) noexcept : ptr_(s.ptr_), ev(s.ev) {
    s.ptr_ = nullptr;
    s.ev = nullptr;
}

std::vector<hipDeviceProp_t> GPUprop;

void initGPUprop() {
    if (GPUprop.empty()) {
        int count = 0;
        HIP_CHECK(hipGetDeviceCount(&count));
        for (int i = 0; i < count; ++i) {
            GPUprop.emplace_back();
            HIP_CHECK(hipGetDeviceProperties(&GPUprop.back(), i));

            std::cout << "GPU " << i << ": " << GPUprop[i].name << "\n SMs: " << GPUprop[i].multiProcessorCount
                      << ", SharedMem: " << GPUprop[i].sharedMemPerMultiprocessor / 1024l << " KB, Blocks/SM: " << GPUprop[i].maxBlocksPerMultiProcessor
                      << ", Threads/SM: " << GPUprop[i].maxThreadsPerMultiProcessor << ", L2 size: " << GPUprop[i].l2CacheSize / (1024l * 1024l)
                      << " MB, Bus: " << (long long)GPUprop[i].memoryBusWidth

                      << "-bit" << std::endl;
        }
    }
}

std::mutex mempool_lock[MAXG];

std::map<int, std::vector<void*>> size_to_memory[MAXG];

FIDESlib::Stream s[MAXG];

#define MEMPOOL true

void* GPUmalloc(int id, int bytes, hipStream_t stream, bool cache) {
    void* ptr = nullptr;

    uint64_t MBs = 1024;

    if (bytes < 64 * 1024) {
        int next_pow2 = 1024;
        while (next_pow2 < bytes) {
            next_pow2 *= 2;
        }
        bytes = next_pow2;
        cache = true;
        MBs = bytes / 1024;
    }
#if MEMPOOL
    if (cache && (bytes & (bytes - 1)) == 0) {
        std::vector<void*>& free_limb = size_to_memory[id][bytes];

        if (s[id].ptr() == nullptr) {
            mempool_lock[id].lock();
            if (s[id].ptr() == nullptr) {
                s[id].init();
            }
            mempool_lock[id].unlock();
        }
        HipCheckErrorModNoSync;
        if (free_limb.empty()) {
            uint64_t* base;
            HIP_CHECK(hipMallocAsync(&base, MBs * 1024 * 1024, s[id].ptr()));

            mempool_lock[id].lock();
            for (uint32_t i = 0; i < MBs * 1024 * 1024; i += bytes) {
                free_limb.emplace_back(((char*)base) + i);
            }

            mempool_lock[id].unlock();
        }
        HipCheckErrorModNoSync;

        s[id].record();
        HipCheckErrorModNoSync;
        HIP_CHECK(hipStreamWaitEvent(stream, s[id].ev));
        stream_clock_work(stream);

        HipCheckErrorModNoSync;
        mempool_lock[id].lock();
        ptr = free_limb.back();
        free_limb.pop_back();
        mempool_lock[id].unlock();

        return ptr;
    }

#endif

    if (0) {
        HIP_CHECK(hipMalloc(&ptr, bytes));
    } else if (1) {
        HIP_CHECK(hipMallocAsync(&ptr, bytes, 0));
    } else {
        if (size_to_memory[id][bytes].empty()) {
            HIP_CHECK(hipSetDevice(id));
            HIP_CHECK(hipMallocAsync(&ptr, bytes, stream));
        } else {
            mempool_lock[id].lock();
            if (size_to_memory[id][bytes].empty()) {
                mempool_lock[id].unlock();
                HIP_CHECK(hipSetDevice(id));
                HIP_CHECK(hipMallocAsync(&ptr, bytes, stream));
            } else {
                ptr = size_to_memory[id][bytes].back();
                size_to_memory[id][bytes].pop_back();
                mempool_lock[id].unlock();
            }
        }
    }

    return ptr;
}

struct pointerdata {
    void* pointer;
    int id;
    int bytes;
};

void streamCallback(void* userData) {

    auto* p = reinterpret_cast<pointerdata*>(userData);

    mempool_lock[p->id].lock();
    size_to_memory[p->id][p->bytes].push_back(p->pointer);
    mempool_lock[p->id].unlock();
    delete p;
}

thread_local bool gpufree_presynced = false;

static hipEvent_t null_barrier_event(int id) {
    static hipEvent_t ev[MAXG] = {};
    if (ev[id] == nullptr) {
        HIP_CHECK(hipEventCreateWithFlags(&ev[id], hipEventDisableTiming));
        HIP_CHECK(hipEventRecord(ev[id], nullptr));
    }
    return ev[id];
}

void GPUfree(void* ptr, int id, int bytes, hipStream_t stream, bool cache) {
    if (bytes < 64 * 1024) {
        int next_pow2 = 1024;
        while (next_pow2 < bytes) {
            next_pow2 *= 2;
        }
        bytes = next_pow2;
        cache = true;
    }

#if MEMPOOL
    if (cache && (bytes & (bytes - 1)) == 0) {
        std::vector<void*>& free_limb = size_to_memory[id][bytes];
        if (s[id].ptr() == nullptr) {
            mempool_lock[id].lock();
            s[id].init();
            mempool_lock[id].unlock();
        }
        HipCheckErrorModNoSync;

        if (!gpufree_presynced) {
            if (stream == nullptr) {
                int dev;
                HIP_CHECK(hipGetDevice(&dev));
                HIP_CHECK(hipSetDevice(id));
                HIP_CHECK(hipStreamWaitEvent(nullptr, null_barrier_event(id), 0));
                HIP_CHECK(hipSetDevice(dev));
            } else
                s[id].wait(stream);
        }

        HipCheckErrorModNoSync;
        mempool_lock[id].lock();
        free_limb.emplace_back(ptr);
        mempool_lock[id].unlock();

        return;
    }
#endif

    if (0) {
        HIP_CHECK(hipFree(ptr));
    } else if (1) {
        HIP_CHECK(hipFreeAsync(ptr, 0));
    } else {
        auto* p = new pointerdata;
        p->id = id;
        p->bytes = bytes;
        p->pointer = ptr;
        HIP_CHECK(hipLaunchHostFunc(stream, streamCallback, p));
    }
}

int GetTargetThreads(int id) {
    return GPUprop[id].multiProcessorCount * GPUprop[id].maxThreadsPerMultiProcessor;
}
}
#ifdef NCCL

namespace {
template <typename F> F real(const char* name) {
    return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}

thread_local int ccl_depth = 0;
thread_local std::vector<hipStream_t> ccl_eager;

hipStream_t ccl_call(hipStream_t s) {
    hipStreamCaptureStatus st;
    HIP_CHECK(hipStreamIsCapturing(s, &st));
    if (st == hipStreamCaptureStatusNone) {
        FIDESlib::ccl_before(s);
        ccl_eager.push_back(s);
    }
    return s;
}

void ccl_end() {
    if (ccl_depth || ccl_eager.empty())
        return;
    FIDESlib::ccl_after(ccl_eager[0]);
    ccl_eager.clear();
}
}

extern "C" {
ncclResult_t ncclGroupStart() {
    static auto fn = real<ncclResult_t (*)()>("ncclGroupStart");
    ++ccl_depth;
    return fn();
}

ncclResult_t ncclGroupEnd() {
    static auto fn = real<ncclResult_t (*)()>("ncclGroupEnd");
    const ncclResult_t r = fn();
    if (ccl_depth) {
        --ccl_depth;
        ccl_end();
    }
    return r;
}

ncclResult_t ncclBroadcast(const void* send, void* recv, size_t count, ncclDataType_t type, int root, ncclComm_t comm, hipStream_t s) {
    static auto fn = real<ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t, int, ncclComm_t, hipStream_t)>("ncclBroadcast");
    const ncclResult_t r = fn(send, recv, count, type, root, comm, ccl_call(s));
    ccl_end();
    return r;
}

ncclResult_t ncclSend(const void* send, size_t count, ncclDataType_t type, int peer, ncclComm_t comm, hipStream_t s) {
    static auto fn = real<ncclResult_t (*)(const void*, size_t, ncclDataType_t, int, ncclComm_t, hipStream_t)>("ncclSend");
    const ncclResult_t r = fn(send, count, type, peer, comm, ccl_call(s));
    ccl_end();
    return r;
}

ncclResult_t ncclRecv(void* recv, size_t count, ncclDataType_t type, int peer, ncclComm_t comm, hipStream_t s) {
    static auto fn = real<ncclResult_t (*)(void*, size_t, ncclDataType_t, int, ncclComm_t, hipStream_t)>("ncclRecv");
    const ncclResult_t r = fn(recv, count, type, peer, comm, ccl_call(s));
    ccl_end();
    return r;
}
}
#endif
