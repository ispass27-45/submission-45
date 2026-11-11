#include "CudaUtils.cuh"
#include "Graphs.cuh"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <list>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>

#include <iostream>
#include <roctracer/roctx.h>

#include "CKKS/Context.cuh"
#define DISABLE_STREAMS false

#include <hip/hip_runtime.h>

#include <dirent.h>
#include <fstream>
#include <map>
#include <mutex>
#include <omp.h>
#include <sched.h>
#include <set>
#include <sstream>
#include <sys/syscall.h>
#include <unordered_map>
#include <vector>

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

thread_local int open_captures = 0;

bool skip_redundant_waits() {
    return open_captures == 0 && !graphs::building();
}
}

void stream_clock_barrier() {
    stream_barriers.fetch_add(1);
}

void stream_clock_work(hipStream_t s) {
    if (s == nullptr)
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    const int q = c.idx(s);
    c.use(q);
    ++c.clock[q][q];
}

void stream_clock_forget(hipEvent_t ev) {
    if (ev == nullptr)
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    c.recorded.erase(ev);
}

namespace {

void clock_record(hipEvent_t ev, hipStream_t s) {
    if (s == nullptr)
        return;
    auto& c = clocks();
    std::lock_guard<std::mutex> g(c.mu);
    const int q = c.idx(s);
    c.use(q);
    if (!skip_redundant_waits() || c.shared[q])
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

void stream_order(hipStream_t waiter, hipStream_t src, hipEvent_t ev, bool recorded) {
    if (waiter == src || clock_redundant(waiter, src, ev, recorded))
        return;
    if (!recorded)
        stream_record(ev, src);
    HIP_CHECK(hipStreamWaitEvent(waiter, ev, 0));
    clock_waited(waiter, ev);
}

void stream_record(hipEvent_t ev, hipStream_t s) {
    HIP_CHECK(hipEventRecord(ev, s));
    clock_record(ev, s);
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

namespace {
std::atomic<uint64_t> capture_epoch{ 0 };
CaptureSync* active_sync[MAXD] = {};
thread_local int synced_dev = -1;
std::atomic<bool> build_synced{ false };

struct Published {
    Stream* s;
    uint64_t epoch;
    uint64_t* flag;
    uint64_t gen;
};

thread_local std::vector<Published> published;
std::atomic<uint64_t> publish_epoch{ 0 };
std::atomic<uint64_t> sync_gens{ 0 };

bool synced() {
    return synced_dev >= 0 || build_synced.load(std::memory_order_relaxed);
}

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

struct Notified {
    hipStream_t s;
    hipEvent_t ev;
    uint64_t seq;
};
thread_local std::vector<Notified> notified;
thread_local uint64_t notify_seq = 0;
thread_local std::unordered_map<hipStream_t, uint64_t> poll_covered;
thread_local std::unordered_map<hipStream_t, hipEvent_t> notify_ev;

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

namespace {
thread_local std::unordered_map<hipEvent_t, hipStream_t> capture_records;
}

void capture_note_record(hipEvent_t ev, hipStream_t s) {
    if (capture_tree.origin)
        capture_records[ev] = s;
}

void capture_note_wait(hipStream_t waiter, hipEvent_t ev, unsigned int flags) {
    auto& t = capture_tree;
    if (!t.origin || flags != hipEventWaitDefault)
        return;
    auto it = capture_records.find(ev);
    if (it != capture_records.end() && it->second != waiter && t.in_capture(it->second))
        t.link(waiter, it->second);
}

void stream_capture_begin(hipStream_t origin) {
    ++open_captures;
    capture_epoch.fetch_add(1, std::memory_order_relaxed);
    auto& t = capture_tree;
    t.parent.clear();
    t.children.clear();
    notified.clear();
    poll_covered.clear();
    capture_records.clear();
    t.origin = origin;
    if (t.origin_ev == nullptr)
        HIP_CHECK(hipEventCreateWithFlags(&t.origin_ev, hipEventDisableTiming));
}

void stream_capture_end() {
    if (synced_dev >= 0)
        active_sync[synced_dev] = nullptr;
    synced_dev = -1;
    published.clear();
    --open_captures;
    capture_epoch.fetch_add(1, std::memory_order_relaxed);
    auto& t = capture_tree;
    t.origin = nullptr;
    t.parent.clear();
    t.children.clear();
    notified.clear();
    poll_covered.clear();
    capture_records.clear();
}

uint64_t stream_capture_epoch() {
    return capture_epoch.load(std::memory_order_relaxed);
}

void stream_epoch_advance() {
    capture_epoch.fetch_add(1, std::memory_order_relaxed);
}

namespace {
constexpr int SYNC_SLOTS = 1 << 14;

__global__ void sync_bump_(uint64_t* replay) {
    __hip_atomic_store(replay, *replay + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void sync_notify_(uint64_t* flag, const uint64_t* replay) {
    __threadfence_system();
    __hip_atomic_store(flag, __hip_atomic_load(replay, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void sync_poll_(const uint64_t* flag, const uint64_t* replay) {
    const uint64_t want = __hip_atomic_load(replay, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    while (__hip_atomic_load(flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < want)
        __builtin_amdgcn_s_sleep(2);
}

struct SyncNodes {
    std::mutex mu;
    std::vector<hipGraphNode_t> seq;
};
SyncNodes sync_nodes[MAXD];

hipGraphNode_t last_captured(hipStream_t s) {
    hipStreamCaptureStatus status;
    const hipGraphNode_t* deps = nullptr;
    size_t n = 0;
    HIP_CHECK(hipStreamGetCaptureInfo_v2(s, &status, nullptr, nullptr, &deps, &n));
    return status == hipStreamCaptureStatusActive && n == 1 ? deps[0] : nullptr;
}

int device_of(Stream& s) {
    if (s.dev < 0)
        HIP_CHECK(hipStreamGetDevice(s.handle(), &s.dev));
    return s.dev;
}

uint64_t* notify(Stream& s, CaptureSync& sy) {
    const int k = sy.next.fetch_add(1, std::memory_order_relaxed);
    if (k >= SYNC_SLOTS)
        throw std::runtime_error("CaptureSync: out of flags");
    uint64_t* flag = sy.mem + k;
    int cur;
    HIP_CHECK(hipGetDevice(&cur));
    HIP_CHECK(hipSetDevice(device_of(s)));
    if (graphs::building())
        graphs::syncKernel(false);
    {

        std::lock_guard<std::mutex> lock(sync_nodes[device_of(s)].mu);
        sync_notify_<<<1, 1, 0, s.handle()>>>(flag, sy.mem);
        if (!graphs::building())
            if (hipGraphNode_t node = last_captured(s.handle()))
                sync_nodes[device_of(s)].seq.push_back(node);
    }
    if (!graphs::building() && capture_tree.origin && device_of(s) == synced_dev) {
        hipEvent_t& ev = notify_ev[s.handle()];
        if (!ev) {
            hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
            HIP_CHECK(hipThreadExchangeStreamCaptureMode(&mode));
            HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            HIP_CHECK(hipThreadExchangeStreamCaptureMode(&mode));
        }
        HIP_CHECK(hipEventRecord(ev, s.handle()));
        auto it = std::find_if(notified.begin(), notified.end(), [&](const Notified& n) { return n.s == s.handle(); });
        if (it == notified.end())
            notified.push_back({ s.handle(), ev, ++notify_seq });
        else
            it->seq = ++notify_seq;
    }
    HIP_CHECK(hipSetDevice(cur));
    return flag;
}

void publish(Stream& s) {
    CaptureSync* sy = active_sync[device_of(s)];
    const uint64_t epoch = publish_epoch.load(std::memory_order_relaxed);
    if (build_synced.load(std::memory_order_relaxed))
        published.push_back({ &s, epoch, nullptr, 0 });
    else
        published.push_back({ &s, epoch, notify(s, *sy), sy->gen });
}

bool sync_wait(Stream& waiter, Stream& src) {
    if (!synced())
        return false;
    CaptureSync* wy = active_sync[device_of(waiter)];
    if (!wy || device_of(src) == device_of(waiter))
        return false;
    CaptureSync* sy = active_sync[device_of(src)];
    if (!sy)
        throw std::runtime_error("multi-GPU capture: wait on a device that is not capturing");

    if (src.snap_gen != sy->gen)
        throw std::runtime_error("multi-GPU capture: wait on a stream its device did not record");
    if (graphs::building())
        graphs::syncKernel(true);
    else if (capture_tree.origin) {
        uint64_t& covered = poll_covered[waiter.handle()];
        for (const Notified& n : notified)
            if (n.seq > covered && n.s != waiter.handle())
                capture_aware_wait(waiter.handle(), n.ev, n.s, hipEventWaitDefault);
        covered = notify_seq;
    }
    {
        std::lock_guard<std::mutex> lock(sync_nodes[device_of(waiter)].mu);
        sync_poll_<<<1, 1, 0, waiter.handle()>>>(src.snap, wy->mem);
        if (!graphs::building())
            if (hipGraphNode_t node = last_captured(waiter.handle()))
                sync_nodes[device_of(waiter)].seq.push_back(node);
    }
    waiter.updated = false;
    return true;
}
}

void stream_capture_sync(CaptureSync& sync, hipStream_t origin) {
    int d;
    HIP_CHECK(hipStreamGetDevice(origin, &d));
    if (!sync.mem) {
        hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
        HIP_CHECK(hipThreadExchangeStreamCaptureMode(&mode));
        HIP_CHECK(hipHostMalloc(&sync.mem, SYNC_SLOTS * sizeof(uint64_t), hipHostMallocCoherent));
        HIP_CHECK(hipThreadExchangeStreamCaptureMode(&mode));
        std::memset(sync.mem, 0, SYNC_SLOTS * sizeof(uint64_t));
    }
    sync.next = 1;
    sync.gen = ++sync_gens;
    active_sync[d] = &sync;
    synced_dev = d;
    {
        std::lock_guard<std::mutex> lock(sync_nodes[d].mu);
        sync_nodes[d].seq.clear();
    }
    sync_bump_<<<1, 1, 0, origin>>>(sync.mem);
}

int chain_sync_nodes(hipGraph_t graph, const std::vector<hipGraphNode_t>& seq) {
    int added = 0;
    std::vector<hipGraphNode_t> deps;
    for (size_t k = 1; k < seq.size(); ++k) {
        size_t n = 0;
        HIP_CHECK(hipGraphNodeGetDependencies(seq[k], nullptr, &n));
        deps.resize(n);
        if (n)
            HIP_CHECK(hipGraphNodeGetDependencies(seq[k], deps.data(), &n));
        if (std::find(deps.begin(), deps.end(), seq[k - 1]) != deps.end())
            continue;
        HIP_CHECK(hipGraphAddDependencies(graph, &seq[k - 1], &seq[k], 1));
        ++added;
    }
    return added;
}

int chain_graph(hipGraph_t graph) {
    size_t n = 0;
    HIP_CHECK(hipGraphGetNodes(graph, nullptr, &n));
    std::vector<hipGraphNode_t> nodes(n);
    HIP_CHECK(hipGraphGetNodes(graph, nodes.data(), &n));

    std::map<hipGraphNode_t, size_t> at;
    for (size_t k = 0; k < n; ++k)
        at[nodes[k]] = k;
    std::vector<hipGraphNode_t> deps;
    for (size_t k = 0; k < n; ++k) {
        size_t m = 0;
        HIP_CHECK(hipGraphNodeGetDependencies(nodes[k], nullptr, &m));
        deps.resize(m);
        if (m)
            HIP_CHECK(hipGraphNodeGetDependencies(nodes[k], deps.data(), &m));
        for (auto d : deps)
            if (at.at(d) >= k)
                return -1;
    }
    return chain_sync_nodes(graph, nodes);
}

int stream_capture_order_syncs(hipGraph_t graph) {
    if (synced_dev < 0)
        return 0;
    SyncNodes& sn = sync_nodes[synced_dev];
    std::lock_guard<std::mutex> lock(sn.mu);
    const int added = chain_sync_nodes(graph, sn.seq);
    sn.seq.clear();
    return added;
}

void stream_publish_snapshot() {
    std::vector<Stream*> done;
    for (const Published& p : published) {
        if (p.epoch != publish_epoch.load(std::memory_order_relaxed))
            continue;
        if (p.flag) {
            p.s->snap = p.flag;
            p.s->snap_gen = p.gen;
            continue;
        }
        CaptureSync* sy = active_sync[device_of(*p.s)];
        if (!sy || std::find(done.begin(), done.end(), p.s) != done.end())
            continue;
        done.push_back(p.s);
        p.s->snap = notify(*p.s, *sy);
        p.s->snap_gen = sy->gen;
    }
    published.clear();
}

void stream_build_sync(std::vector<CaptureSync>& syncs, const std::vector<int>& devices) {
    for (size_t i = 0; i < devices.size(); ++i) {
        CaptureSync& sy = syncs[i];
        if (!sy.mem) {
            HIP_CHECK(hipHostMalloc(&sy.mem, SYNC_SLOTS * sizeof(uint64_t), hipHostMallocCoherent));
            std::memset(sy.mem, 0, SYNC_SLOTS * sizeof(uint64_t));
        }
        sy.next = 1;
        sy.gen = ++sync_gens;
        active_sync[devices[i]] = &sy;
    }
    build_synced = true;
}

void stream_build_sync_end(const std::vector<int>& devices) {
    build_synced = false;
    for (int d : devices)
        active_sync[d] = nullptr;
    publish_epoch.fetch_add(1, std::memory_order_relaxed);
}

void stream_sync_bump(CaptureSync& sync) {
    sync_bump_<<<1, 1, 0, nullptr>>>(sync.mem);
}

void stream_capture_join() {
    auto& t = capture_tree;
    if (synced_dev < 0 || !t.origin)
        return;
    static thread_local std::vector<hipEvent_t> evs;
    size_t k = 0;
    for (auto& [st, p] : t.parent) {
        if (k == evs.size()) {
            hipStreamCaptureMode mode = hipStreamCaptureModeRelaxed;
            HIP_CHECK(hipThreadExchangeStreamCaptureMode(&mode));
            HIP_CHECK(hipEventCreateWithFlags(&evs.emplace_back(), hipEventDisableTiming));
            HIP_CHECK(hipThreadExchangeStreamCaptureMode(&mode));
        }
        HIP_CHECK(hipEventRecord(evs[k], st));
        HIP_CHECK(hipStreamWaitEvent(t.origin, evs[k], 0));
        ++k;
    }
}

void free_capture_sync(CaptureSync& sync) {
    if (sync.mem)
        HIP_CHECK(hipHostFree(sync.mem));
    sync.mem = nullptr;
}

void Stream::record(bool external) {

    HipCheckErrorModNoSync;
#if !DISABLE_STREAMS

    assert(ptr_ != nullptr);
    assert(ev != nullptr);
    if (synced() && active_sync[device_of(*this)])
        publish(*this);
    HIP_CHECK(hipEventRecordWithFlags(ev, ptr_, external ? hipEventRecordExternal : hipEventRecordDefault));
    updated = true;
    ev_epoch = stream_capture_epoch();
    clock_record(ev, ptr_);
#endif
}

void Stream::wait_recorded(const Stream& s) {
    if (ptr_ == 0 || s.ptr_ == 0 || ptr_ == s.ptr_)
        return;
#if !DISABLE_STREAMS

    if (sync_wait(*this, const_cast<Stream&>(s)))
        return;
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
    if (sync_wait(*this, s))
        return;
    if (s.updated && s.ev_epoch != stream_capture_epoch())
        s.updated = false;
    if (s.updated && clock_stale(s.ev, s.ptr_))
        s.updated = false;
    if (!external && clock_redundant(ptr_, s.ptr_, s.ev, s.updated))
        return;
    if (!s.updated) {
        assert(!external);
        HipCheckErrorModNoSync;
        if (synced() && active_sync[device_of(s)])
            publish(s);
        HIP_CHECK(hipEventRecordWithFlags(s.ev, s.ptr_, hipEventRecordDefault));
        s.updated = true;
        s.ev_epoch = stream_capture_epoch();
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
    if (synced()) {
        int d;
        HIP_CHECK(hipStreamGetDevice(s, &d));
        if (d != device_of(*this))
            throw std::runtime_error("multi-GPU capture: wait on another device's raw stream");
    }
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
    if (graphs::building())
        return graphs::alloc(bytes, stream);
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
    if (graphs::building()) {
        graphs::free(ptr, bytes, stream);
        return;
    }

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
