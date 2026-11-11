#include "CudaUtils.cuh"
#include "Graphs.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <mutex>
#include <omp.h>
#include <stdexcept>
#include <string>

#ifdef NCCL
#include "rccl.h"
#endif

namespace FIDESlib::graphs {
namespace {
std::vector<Entry*> active;
thread_local Entry* current = nullptr;
std::atomic<int> lazy{ 0 };
thread_local int own = 0;
thread_local int syncNext = 0;
thread_local bool builder = false;
std::mutex buildMutex;
constexpr size_t ALIGN = 256;
constexpr size_t SMALL = 64 * 1024;
constexpr size_t SCRATCH_CHUNK = 64ull << 20;
constexpr size_t TABLES_CHUNK = 2ull << 20;
constexpr size_t GHOST_CHUNK = 2ull << 20;
constexpr size_t SCRATCH_SPAN = 64ull << 30;
constexpr size_t TABLES_SPAN = 1ull << 30;
constexpr size_t GHOST_SPAN = 64ull << 30;
constexpr int MAX_TABLES = 8;

size_t roundUp(size_t x) {
    return (x + ALIGN - 1) / ALIGN * ALIGN;
}

bool inside(const void* p, const Region& r) {
    return r.base && p >= r.base && p < r.base + r.mapped;
}

void grant(Region& r, size_t at, size_t bytes) {
    std::vector<hipMemAccessDesc> a(r.access.size());
    for (size_t i = 0; i < a.size(); ++i) {
        a[i].location.type = hipMemLocationTypeDevice;
        a[i].location.id = r.access[i];
        a[i].flags = hipMemAccessFlagsProtReadWrite;
    }
    HIP_CHECK(hipMemSetAccess(r.base + at, bytes, a.data(), a.size()));
}

void mapChunk(Region& r, int device) {
    if (r.mapped + r.chunk > r.reserved)
        throw std::runtime_error("graph build: memory range exhausted");
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    hipMemGenericAllocationHandle_t h;
    HIP_CHECK(hipMemCreate(&h, r.chunk, &prop, 0));
    HIP_CHECK(hipMemMap(r.base + r.mapped, r.chunk, 0, h, 0));
    grant(r, r.mapped, r.chunk);
    r.chunks.push_back(h);
    r.mapped += r.chunk;
}

std::map<int, hipMemGenericAllocationHandle_t> junk;

void makeJunk(int device, size_t bytes) {
    if (junk.count(device))
        return;
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = device;
    HIP_CHECK(hipMemCreate(&junk[device], bytes, &prop, 0));
}

void mapGhost(Region& r, int device) {
    if (r.mapped + r.chunk > r.reserved)
        throw std::runtime_error("graph build: memory range exhausted");
    HIP_CHECK(hipMemMap(r.base + r.mapped, r.chunk, 0, junk.at(device), 0));
    grant(r, r.mapped, r.chunk);
    r.mapped += r.chunk;
}

void release(Region& r) {
    if (!r.base)
        return;
    for (size_t at = 0; at < r.mapped; at += r.chunk)
        (void)hipMemUnmap(r.base + at, r.chunk);
    for (auto h : r.chunks)
        (void)hipMemRelease(h);
    (void)hipMemAddressFree(r.base, r.reserved);
}

void fail(Entry& entry, const char* what) {
    if (entry.errors++ < 3) {
        fprintf(stderr, "graph build: %s\n", what);
        void* f[16];
        backtrace_symbols_fd(f, backtrace(f, 16), 2);
    }
}

struct Shared {
    Region scratch;
    hipStream_t stream = nullptr;
};

std::map<int, Shared> sharedOf;

void* bump(Entry& entry, Region& r, size_t bytes) {
    const size_t at = r.used;
    r.used += roundUp(bytes);
    if (entry.shared && &r == &entry.scratch) {
        Region& all = sharedOf.at(entry.device).scratch;
        while (r.used > all.mapped)
            mapChunk(all, entry.device);
        r.mapped = all.mapped;
    }
    while (r.used > r.mapped)
        (&r == &entry.ghost ? mapGhost : mapChunk)(r, entry.device);
    return r.base + at;
}

Entry* route(hipStream_t s) {
    if (active.empty() || lazy.load(std::memory_order_relaxed) || own || !(builder || omp_in_parallel()))
        return nullptr;
    if (active.size() == 1)
        return active[0];
    int d;
    if (s)
        HIP_CHECK(hipStreamGetDevice(s, &d));
    else
        HIP_CHECK(hipGetDevice(&d));
    for (Entry* e : active)
        if (e->device == d)
            return e;
    fail(*active[0], "work on a device outside the build");
    return active[0];
}

struct Rec {
    Entry* prev;
    std::unique_lock<std::recursive_mutex> lock;

    explicit Rec(Entry* e) : prev(current) {
        if (e)
            lock = std::unique_lock<std::recursive_mutex>(e->mu);
        current = e;
    }

    ~Rec() {
        current = prev;
    }
};

std::vector<uint32_t> joined(const std::vector<hipGraphNode_t>& nodes) {
    std::vector<uint32_t> c;
    for (hipGraphNode_t n : nodes) {
        const auto& d = current->stamps.at(n).clock;
        if (c.size() < d.size())
            c.resize(d.size());
        for (size_t i = 0; i < d.size(); ++i)
            c[i] = std::max(c[i], d[i]);
    }
    return c;
}

void stamp(hipGraphNode_t n, hipStream_t s, const std::vector<hipGraphNode_t>& deps) {
    auto [it, fresh] = current->lanes.try_emplace(s, static_cast<int>(current->laneSeq.size()));
    if (fresh)
        current->laneSeq.push_back(0);
    const int q = it->second;
    auto c = joined(deps);
    if (c.size() <= static_cast<size_t>(q))
        c.resize(q + 1);
    c[q] = ++current->laneSeq[q];
    current->stamps[n] = { q, c[q], std::move(c) };
}

void addNode(hipStream_t s, const std::function<hipError_t(hipGraphNode_t*, const hipGraphNode_t*, size_t)>& add, const std::vector<hipGraphNode_t>& extra = {}) {
    if (s == nullptr) {
        fail(*current, "work on the null stream");
        return;
    }
    auto& last = current->streamNodes[s];
    if (last.empty() && current->barrier)
        last = { current->barrier };
    for (hipGraphNode_t e : extra)
        if (std::find(last.begin(), last.end(), e) == last.end())
            last.push_back(e);
    hipGraphNode_t n;
    HIP_CHECK(add(&n, last.data(), last.size()));
    stamp(n, s, last);
    last = { n };
}

std::vector<hipGraphNode_t> frontier(hipStream_t s) {
    auto it = current->streamNodes.find(s);
    if (it != current->streamNodes.end() && !it->second.empty())
        return it->second;
    if (current->barrier)
        return { current->barrier };
    return {};
}

bool covered(const std::vector<uint32_t>& c, const Entry::Stamp& st) {
    return st.lane < static_cast<int>(c.size()) && c[st.lane] >= st.seq;
}

void addBarrier(const std::function<hipError_t(hipGraphNode_t*, const hipGraphNode_t*, size_t)>& add) {
    std::vector<hipGraphNode_t> deps;
    if (current->barrier)
        deps.push_back(current->barrier);
    for (auto& [st, last] : current->streamNodes)
        for (hipGraphNode_t n : last)
            if (std::find(deps.begin(), deps.end(), n) == deps.end())
                deps.push_back(n);
    hipGraphNode_t n;
    HIP_CHECK(add(&n, deps.data(), deps.size()));
    stamp(n, nullptr, deps);
    current->barrier = n;
    for (auto& [st, last] : current->streamNodes)
        last = { n };
}

template <typename F> F real(const char* name) {
    return reinterpret_cast<F>(dlsym(RTLD_NEXT, name));
}

struct Sources {
    void** t[MAX_TABLES];
};

__global__ void patch_(void** base, const uint32_t* at, const uint16_t* from, int n, int width, Sources src) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        base[at[i]] = src.t[from[i] / width][from[i] % width];
}
}

Entry::~Entry() {
    if (stream)
        (void)hipStreamSynchronize(stream);
    if (exec)
        (void)hipGraphExecDestroy(exec);
    if (!shared)
        release(scratch);
    release(tables);
    release(ghost);
    if (patchAt)
        (void)hipFree(patchAt);
    for (hipEvent_t ev : marks)
        (void)hipEventDestroy(ev);
    if (done)
        (void)hipEventDestroy(done);
    if (stream && !shared)
        (void)hipStreamDestroy(stream);

}

bool building() {
    return !active.empty() && !lazy.load(std::memory_order_relaxed) && (builder || omp_in_parallel());
}

bool isTable(const void* p) {
    if (!building())
        return false;
    for (Entry* e : active)
        if (inside(p, e->tables))
            return true;
    return false;
}

void* constant(size_t bytes) {
    Rec r(route(nullptr));
    return bump(*current, current->tables, bytes);
}

Lazy::Lazy() {
    if (active.size() > 1 && omp_in_parallel())
        fail(*active[0], "context state made inside a parallel region");
    ++lazy;
}

Lazy::~Lazy() {
    --lazy;
}

Ghost::Ghost() {
    for (Entry* e : active)
        e->ghosting = true;
}

Ghost::~Ghost() {
    for (Entry* e : active)
        e->ghosting = false;
}

void syncKernel(bool poll) {
    syncNext = poll ? 2 : 1;
}

void* alloc(size_t bytes, hipStream_t s) {
    Rec r(route(s));
    Entry& entry = *current;
    if (bytes < SMALL)
        return constant(bytes);
    if (entry.ghosting)
        return bump(entry, entry.ghost, bytes);

    std::vector<uint32_t> now;
    bool joinedNow = false;
    for (size_t i = 0; i < entry.freed.size(); ++i) {
        if (entry.freed[i].bytes != bytes)
            continue;
        if (!joinedNow) {
            now = joined(frontier(s));
            joinedNow = true;
        }
        const auto& last = entry.freed[i].last;
        if (std::all_of(last.begin(), last.end(), [&](hipGraphNode_t n) { return covered(now, entry.stamps.at(n)); })) {
            void* p = entry.freed[i].p;
            entry.freed.erase(entry.freed.begin() + i);
            return p;
        }
    }
    return bump(entry, entry.scratch, bytes);
}

void free(void* p, size_t bytes, hipStream_t s) {
    Rec r(route(s));
    Entry& entry = *current;
    if (inside(p, entry.tables) || inside(p, entry.ghost))
        return;
    if (!inside(p, entry.scratch)) {
        entry.kept.push_back(p);
        return;
    }
    if (s == nullptr) {
        fail(entry, "scratch freed on the null stream");
        return;
    }
    entry.freed.push_back({ p, bytes, frontier(s) });
}

namespace {
void open(Entry& entry, int device, const std::vector<int>& devices, bool shared) {
    HIP_CHECK(hipSetDevice(device));
    entry.device = device;
    entry.shared = shared;
    entry.scratch.reserved = SCRATCH_SPAN;
    entry.tables.reserved = TABLES_SPAN;
    entry.scratch.chunk = SCRATCH_CHUNK;
    entry.tables.chunk = TABLES_CHUNK;
    entry.ghost.reserved = GHOST_SPAN;
    entry.ghost.chunk = GHOST_CHUNK;
    entry.scratch.access = entry.tables.access = entry.ghost.access = devices;
    makeJunk(device, GHOST_CHUNK);
    if (shared) {
        Shared& s = sharedOf[device];
        if (!s.stream) {
            HIP_CHECK(hipStreamCreateWithFlags(&s.stream, 0));
            s.scratch.reserved = SCRATCH_SPAN;
            s.scratch.chunk = SCRATCH_CHUNK;
            HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&s.scratch.base), SCRATCH_SPAN, 0, nullptr, 0));
        }
        const size_t had = s.scratch.access.size();
        for (int d : devices)
            if (std::find(s.scratch.access.begin(), s.scratch.access.end(), d) == s.scratch.access.end())
                s.scratch.access.push_back(d);
        if (s.scratch.access.size() != had && s.scratch.mapped)
            grant(s.scratch, 0, s.scratch.mapped);
        entry.stream = s.stream;
        entry.scratch.base = s.scratch.base;
        entry.scratch.mapped = s.scratch.mapped;
    } else {
        HIP_CHECK(hipStreamCreateWithFlags(&entry.stream, 0));
        HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&entry.scratch.base), SCRATCH_SPAN, 0, nullptr, 0));
    }
    HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&entry.tables.base), TABLES_SPAN, 0, nullptr, 0));
    HIP_CHECK(hipMemAddressReserve(reinterpret_cast<void**>(&entry.ghost.base), GHOST_SPAN, 0, nullptr, 0));
    HIP_CHECK(hipGraphCreate(&entry.graph, 0));
    if (devices.size() > 1)
        HIP_CHECK(hipStreamCreateWithFlags(&entry.ccl, hipStreamNonBlocking));
}

void close(Entry& entry, bool failed) {
    entry.stamps.clear();
    hipGraph_t graph = entry.graph;
    entry.graph = nullptr;
    if (entry.ccl)
        HIP_CHECK(hipStreamDestroy(entry.ccl));
    entry.ccl = nullptr;
    for (auto& [s, last] : entry.streamNodes)
        entry.order.push_back(s);
    if (!failed) {
        HIP_CHECK(hipSetDevice(entry.device));
        if (!entry.staging.empty())
            HIP_CHECK(hipMemcpy(entry.tables.base, entry.staging.data(), entry.staging.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipGraphInstantiateWithFlags(&entry.exec, graph, hipGraphInstantiateFlagUseNodePriority));
    }
    HIP_CHECK(hipGraphDestroy(graph));
    for (hipGraph_t c : entry.children)
        HIP_CHECK(hipGraphDestroy(c));
    entry.children.clear();
}
}

void build(Entry& entry, const std::function<void()>& body, bool shared) {
    int device;
    HIP_CHECK(hipGetDevice(&device));
    build({ &entry }, { device }, body, shared, {});
}

void build(const std::vector<Entry*>& entries, const std::vector<int>& devices, const std::function<void()>& body, bool shared, const std::function<void(int)>& root) {
    std::lock_guard<std::mutex> g(buildMutex);
    int device;
    HIP_CHECK(hipGetDevice(&device));
    for (size_t i = 0; i < entries.size(); ++i)
        open(*entries[i], devices[i], devices, shared);

    stream_capture_begin(nullptr);
    active = entries;
    builder = true;
    try {
        for (size_t i = 0; root && i < entries.size(); ++i) {
            HIP_CHECK(hipSetDevice(devices[i]));
            entries[i]->rooting = true;
            root(static_cast<int>(i));
            entries[i]->rooting = false;
        }
        HIP_CHECK(hipSetDevice(device));
        body();
    } catch (...) {
        active.clear();
        builder = false;
        stream_capture_end();
        for (Entry* e : entries)
            close(*e, true);
        HIP_CHECK(hipSetDevice(device));
        throw;
    }
    active.clear();
    builder = false;
    stream_capture_end();
    for (Entry* en : entries) {
        std::vector<hipGraphNode_t> seq;
        size_t i = 0;
        for (auto& p : en->polls) {
            for (; i < p.before; ++i)
                seq.push_back(en->notifies[i].node);
            seq.push_back(p.node);
        }
        for (; i < en->notifies.size(); ++i)
            seq.push_back(en->notifies[i].node);
        chain_sync_nodes(en->graph, seq);

        if (!seq.empty())
            chain_graph(en->graph);
    }
    int errors = 0;
    for (Entry* e : entries)
        errors += e->errors;
    for (Entry* e : entries)
        close(*e, errors > 0);
    HIP_CHECK(hipSetDevice(device));
    if (errors)
        throw std::runtime_error("graph build: " + std::to_string(errors) + " calls a graph cannot hold");
}

void bindSlots(Entry& entry, const std::vector<void*>& slots, int width) {
    if (slots.size() > static_cast<size_t>(MAX_TABLES * width))
        throw std::runtime_error("graph build: too many bound tables");
    std::unordered_map<void*, uint16_t> slot;
    for (size_t k = 0; k < slots.size(); ++k)
        if (slots[k])
            slot[slots[k]] = static_cast<uint16_t>(k);
    std::vector<uint32_t> at;
    std::vector<uint16_t> from;
    for (size_t o = 0; o + sizeof(void*) <= entry.staging.size(); o += sizeof(void*)) {
        if (!entry.written[o])
            continue;
        void* w;
        std::memcpy(&w, entry.staging.data() + o, sizeof w);
        auto it = slot.find(w);
        if (it != slot.end()) {
            at.push_back(static_cast<uint32_t>(o / sizeof(void*)));
            from.push_back(it->second);
        } else if (inside(w, entry.ghost))
            throw std::runtime_error("graph build: a table points inside an operand");
    }
    entry.patches = static_cast<int>(at.size());
    entry.width = width;
    if (at.empty())
        return;
    HIP_CHECK(hipMalloc(&entry.patchAt, at.size() * (sizeof(uint32_t) + sizeof(uint16_t))));
    entry.patchFrom = reinterpret_cast<uint16_t*>(entry.patchAt + at.size());
    HIP_CHECK(hipMemcpy(entry.patchAt, at.data(), at.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(entry.patchFrom, from.data(), from.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
}

void patch(Entry& entry, hipStream_t s, const std::vector<void**>& tables) {
    if (!entry.patches)
        return;
    Sources src{};
    std::copy(tables.begin(), tables.end(), src.t);
    patch_<<<(entry.patches + 255) / 256, 256, 0, s>>>(reinterpret_cast<void**>(entry.tables.base), entry.patchAt, entry.patchFrom, entry.patches, entry.width, src);
}

void noteStream(const void* owner, hipStream_t s) {
    Rec r(route(s));
    auto& o = current->owners[s];
    if (std::find(o.begin(), o.end(), owner) == o.end())
        o.push_back(owner);
}

void dropOwned(Entry& entry, const std::vector<const void*>& mine) {
    auto owned = [&](hipStream_t s) {
        auto it = entry.owners.find(s);
        return it != entry.owners.end() &&
            std::all_of(it->second.begin(), it->second.end(), [&](const void* o) { return std::find(mine.begin(), mine.end(), o) != mine.end(); });
    };
    entry.order.erase(std::remove_if(entry.order.begin(), entry.order.end(), owned), entry.order.end());
}

void launch(Entry& entry, const std::vector<hipStream_t>& with, const std::function<void(hipStream_t)>& bind) {
    std::vector<hipStream_t> streams = entry.order;
    for (hipStream_t s : with)
        if (std::find(streams.begin(), streams.end(), s) == streams.end())
            streams.push_back(s);
    while (entry.marks.size() < streams.size() + 1) {
        hipEvent_t ev;
        HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
        entry.marks.push_back(ev);
    }
    if (!entry.done)
        HIP_CHECK(hipEventCreateWithFlags(&entry.done, hipEventDisableTiming));
    for (size_t i = 0; i < streams.size(); ++i)
        stream_order(entry.stream, streams[i], entry.marks[i]);
    for (hipEvent_t ev : entry.external)
        HIP_CHECK(hipStreamWaitEvent(entry.stream, ev, 0));
    if (entry.joinsDevice) {
        HIP_CHECK(hipEventRecord(entry.marks[streams.size()], nullptr));
        HIP_CHECK(hipStreamWaitEvent(entry.stream, entry.marks[streams.size()], 0));
    }
    bind(entry.stream);
    if (entry.lastCcl)
        ccl_before(entry.stream);
    HIP_CHECK(hipGraphLaunch(entry.exec, entry.stream));
    if (entry.lastCcl)
        ccl_after(entry.stream);
    stream_clock_work(entry.stream);
    stream_record(entry.done, entry.stream);
    for (hipStream_t s : streams)
        stream_order(s, entry.stream, entry.done, true);
    if (entry.joinsDevice)
        HIP_CHECK(hipStreamWaitEvent(nullptr, entry.done, 0));
    stream_epoch_advance();
}
}

using namespace FIDESlib::graphs;

extern "C" {
hipError_t hipLaunchKernel(const void* f, dim3 grid, dim3 block, void** args, size_t shmem, hipStream_t s) {
    static auto fn = real<hipError_t (*)(const void*, dim3, dim3, void**, size_t, hipStream_t)>("hipLaunchKernel");
    Rec r(route(s));
    if (!current)
        return fn(f, grid, block, args, shmem, s);
    hipKernelNodeParams p{};
    p.func = const_cast<void*>(f);
    p.gridDim = grid;
    p.blockDim = block;
    p.sharedMemBytes = static_cast<unsigned int>(shmem);
    p.kernelParams = args;
    if (!s && current->rooting) {
        addBarrier([&](hipGraphNode_t* n, const hipGraphNode_t* d, size_t nd) { return hipGraphAddKernelNode(n, current->graph, d, nd, &p); });
        return hipSuccess;
    }
    const int sync = syncNext;
    syncNext = 0;
    addNode(s, [&](hipGraphNode_t* n, const hipGraphNode_t* d, size_t nd) { return hipGraphAddKernelNode(n, current->graph, d, nd, &p); });
    if (sync == 1)
        current->notifies.push_back({ current->streamNodes[s].front(), 0 });
    else if (sync == 2)
        current->polls.push_back({ current->streamNodes[s].front(), current->notifies.size() });
    return hipSuccess;
}

hipError_t hipEventRecord(hipEvent_t ev, hipStream_t s) {
    static auto fn = real<hipError_t (*)(hipEvent_t, hipStream_t)>("hipEventRecord");
    Rec r(route(s));
    if (!current) {
        if (own)
            FIDESlib::capture_note_record(ev, s);
        return fn(ev, s);
    }
    current->eventNodes[ev] = current->streamNodes[s];
    return hipSuccess;
}

hipError_t hipEventRecordWithFlags(hipEvent_t ev, hipStream_t s, unsigned int flags) {
    static auto fn = real<hipError_t (*)(hipEvent_t, hipStream_t, unsigned int)>("hipEventRecordWithFlags");
    Rec r(route(s));
    if (!current) {
        if (own)
            FIDESlib::capture_note_record(ev, s);
        return fn(ev, s, flags);
    }
    current->eventNodes[ev] = current->streamNodes[s];
    return hipSuccess;
}

hipError_t hipStreamWaitEvent(hipStream_t s, hipEvent_t ev, unsigned int flags) {
    static auto fn = real<hipError_t (*)(hipStream_t, hipEvent_t, unsigned int)>("hipStreamWaitEvent");
    Rec r(route(s));
    if (!current) {
        if (own)
            FIDESlib::capture_note_wait(s, ev, flags);
        return fn(s, ev, flags);
    }
    if (s == nullptr) {
        fail(*current, "wait on the null stream");
        return hipSuccess;
    }
    auto it = current->eventNodes.find(ev);
    if (it == current->eventNodes.end()) {
        for (Entry* e : active)
            if (e != current && e->eventNodes.count(ev)) {
                fail(*current, "wait on another device's work");
                return hipSuccess;
            }
        auto& ext = current->external;
        if (std::find(ext.begin(), ext.end(), ev) == ext.end())
            ext.push_back(ev);
        return hipSuccess;
    }
    auto& last = current->streamNodes[s];
    for (hipGraphNode_t n : it->second)
        if (std::find(last.begin(), last.end(), n) == last.end())
            last.push_back(n);
    return hipSuccess;
}

hipError_t hipMemsetAsync(void* dst, int value, size_t bytes, hipStream_t s) {
    static auto fn = real<hipError_t (*)(void*, int, size_t, hipStream_t)>("hipMemsetAsync");
    Rec r(route(s));
    if (!current)
        return fn(dst, value, bytes, s);
    hipMemsetParams p{};
    if (inside(dst, current->ghost))
        fail(*current, "memset of an operand");
    p.dst = dst;
    p.value = static_cast<unsigned int>(value);
    p.elementSize = 1;
    p.width = bytes;
    p.height = 1;
    addNode(s, [&](hipGraphNode_t* n, const hipGraphNode_t* d, size_t nd) { return hipGraphAddMemsetNode(n, current->graph, d, nd, &p); });
    return hipSuccess;
}

hipError_t hipMemcpyAsync(void* dst, const void* src, size_t bytes, hipMemcpyKind kind, hipStream_t s) {
    static auto fn = real<hipError_t (*)(void*, const void*, size_t, hipMemcpyKind, hipStream_t)>("hipMemcpyAsync");
    Rec r(route(s));
    if (!current)
        return fn(dst, src, bytes, kind, s);
    Entry& entry = *current;
    bool fromHost = kind == hipMemcpyHostToDevice;
    if (kind == hipMemcpyDefault) {
        hipPointerAttribute_t a{};
        fromHost = hipPointerGetAttributes(&a, src) != hipSuccess || a.type == hipMemoryTypeHost || a.type == hipMemoryTypeUnregistered;
        (void)hipGetLastError();
    }
    if (kind == hipMemcpyDeviceToHost) {
        fail(entry, "device to host copy");
        return hipSuccess;
    }
    if (!fromHost) {
        if (inside(dst, entry.ghost) || inside(src, entry.ghost))
            fail(entry, "copy of an operand");
        addNode(s, [&](hipGraphNode_t* n, const hipGraphNode_t* d, size_t nd) {
            return hipGraphAddMemcpyNode1D(n, entry.graph, d, nd, dst, src, bytes, hipMemcpyDeviceToDevice);
        });
        return hipSuccess;
    }
    if (!inside(dst, entry.tables)) {
        fail(entry, "host to device copy outside the graph's tables");
        return hipSuccess;
    }
    const size_t at = static_cast<char*>(dst) - entry.tables.base;
    if (entry.staging.size() < at + bytes) {
        entry.staging.resize(at + bytes);
        entry.written.resize(at + bytes);
    }

    if (std::find(entry.written.begin() + at, entry.written.begin() + at + bytes, true) != entry.written.begin() + at + bytes)
        fail(entry, "constant table written twice");
    std::fill(entry.written.begin() + at, entry.written.begin() + at + bytes, true);
    std::memcpy(entry.staging.data() + at, src, bytes);
    return hipSuccess;
}

hipError_t hipMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice, size_t bytes, hipStream_t s) {
    static auto fn = real<hipError_t (*)(void*, int, const void*, int, size_t, hipStream_t)>("hipMemcpyPeerAsync");
    Rec r(route(s));
    if (!current)
        return fn(dst, dstDevice, src, srcDevice, bytes, s);

    hipMemcpy3DParms m{};
    m.srcPtr = make_hipPitchedPtr(const_cast<void*>(src), bytes, bytes, 1);
    m.dstPtr = make_hipPitchedPtr(dst, bytes, bytes, 1);
    m.extent = make_hipExtent(bytes, 1, 1);
    m.kind = hipMemcpyDefault;
    addNode(s, [&](hipGraphNode_t* n, const hipGraphNode_t* d, size_t nd) { return hipGraphAddMemcpyNode(n, current->graph, d, nd, &m); });
    return hipSuccess;
}

hipError_t hipMallocAsync(void** p, size_t bytes, hipStream_t s) {
    static auto fn = real<hipError_t (*)(void**, size_t, hipStream_t)>("hipMallocAsync");
    Rec r(route(s));
    if (!current)
        return fn(p, bytes, s);
    *p = alloc(bytes, s);
    return hipSuccess;
}

hipError_t hipFreeAsync(void* p, hipStream_t s) {
    static auto fn = real<hipError_t (*)(void*, hipStream_t)>("hipFreeAsync");
    Rec r(route(s));
    if (!current)
        return fn(p, s);
    free(p, 0, s);
    return hipSuccess;
}

hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src, size_t bytes, size_t offset, hipMemcpyKind kind, hipStream_t s) {
    static auto fn = real<hipError_t (*)(const void*, const void*, size_t, size_t, hipMemcpyKind, hipStream_t)>("hipMemcpyToSymbolAsync");
    Rec r(route(s));
    if (!current)
        return fn(symbol, src, bytes, offset, kind, s);
    auto& copy = current->hostCopies.emplace_back(static_cast<const char*>(src), static_cast<const char*>(src) + bytes);
    auto add = [&](hipGraphNode_t* n, const hipGraphNode_t* d, size_t nd) {
        return hipGraphAddMemcpyNodeToSymbol(n, current->graph, d, nd, symbol, copy.data(), bytes, offset, hipMemcpyHostToDevice);
    };
    if (s == nullptr) {
        addBarrier(add);
        current->joinsDevice = true;
    } else
        addNode(s, add);
    return hipSuccess;
}

#define FIDESLIB_GRAPHS_FORBID(NAME, PARAMS, ARGS)          \
    hipError_t NAME PARAMS {                                \
        static auto fn = real<hipError_t(*) PARAMS>(#NAME); \
        if (Entry* e = route(nullptr))                      \
            fail(*e, #NAME " inside an operation");         \
        return fn ARGS;                                     \
    }
FIDESLIB_GRAPHS_FORBID(hipDeviceSynchronize, (), ())
FIDESLIB_GRAPHS_FORBID(hipStreamSynchronize, (hipStream_t s), (s))
FIDESLIB_GRAPHS_FORBID(hipEventSynchronize, (hipEvent_t e), (e))
FIDESLIB_GRAPHS_FORBID(hipMemcpy, (void* d, const void* s, size_t b, hipMemcpyKind k), (d, s, b, k))
FIDESLIB_GRAPHS_FORBID(hipMemset, (void* d, int v, size_t b), (d, v, b))
FIDESLIB_GRAPHS_FORBID(hipMemcpyToSymbol, (const void* y, const void* s, size_t b, size_t o, hipMemcpyKind k), (y, s, b, o, k))
FIDESLIB_GRAPHS_FORBID(hipLaunchHostFunc, (hipStream_t s, hipHostFn_t f, void* u), (s, f, u))
#undef FIDESLIB_GRAPHS_FORBID
}

#ifdef NCCL
namespace {

struct Group {
    int depth = 0;
    Entry* entry = nullptr;
    std::vector<hipStream_t> streams;
    std::vector<hipStream_t> eager;
};

thread_local Group group;

hipStream_t groupStream(hipStream_t s, const void* a, const void* b) {
    Entry* to = route(s);
    if (!to) {
        hipStreamCaptureStatus st;
        HIP_CHECK(hipStreamIsCapturing(s, &st));
        if (st == hipStreamCaptureStatusNone) {
            FIDESlib::ccl_before(s);
            group.eager.push_back(s);
        }
        return s;
    }
    for (Entry* e : active)
        if (inside(a, e->ghost) || inside(b, e->ghost))
            fail(*to, "RCCL call on an operand");
    if (!group.entry) {
        group.entry = to;
        HIP_CHECK(hipStreamBeginCapture(to->ccl, hipStreamCaptureModeThreadLocal));
    } else if (group.entry != to)
        fail(*to, "one RCCL group on several devices");
    group.streams.push_back(s);
    return group.entry->ccl;
}

void groupEnd() {
    if (group.depth)
        return;
    if (!group.eager.empty())
        FIDESlib::ccl_after(group.eager[0]);
    group.eager.clear();
    if (!group.entry)
        return;
    Rec r(group.entry);
    hipGraph_t child;
    HIP_CHECK(hipStreamEndCapture(current->ccl, &child));
    std::vector<hipGraphNode_t> deps;
    if (current->lastCcl)
        deps.push_back(current->lastCcl);
    for (hipStream_t st : group.streams)
        for (hipGraphNode_t n : frontier(st))
            if (std::find(deps.begin(), deps.end(), n) == deps.end())
                deps.push_back(n);
    hipGraphNode_t n;
    HIP_CHECK(hipGraphAddChildGraphNode(&n, current->graph, deps.data(), deps.size(), child));
    current->children.push_back(child);
    current->lastCcl = n;
    stamp(n, group.streams[0], deps);
    for (hipStream_t st : group.streams)
        current->streamNodes[st] = { n };
    group = {};
}

template <typename F, typename... A> ncclResult_t unrecorded(F fn, A... a) {
    ++own;
    const ncclResult_t r = fn(a...);
    --own;
    return r;
}
}

extern "C" {
ncclResult_t ncclGroupStart() {
    static auto fn = real<ncclResult_t (*)()>("ncclGroupStart");
    ++group.depth;
    return unrecorded(fn);
}

ncclResult_t ncclGroupEnd() {
    static auto fn = real<ncclResult_t (*)()>("ncclGroupEnd");
    const ncclResult_t r = unrecorded(fn);
    if (group.depth) {
        --group.depth;
        groupEnd();
    }
    return r;
}

ncclResult_t ncclBroadcast(const void* send, void* recv, size_t count, ncclDataType_t type, int root, ncclComm_t comm, hipStream_t s) {
    static auto fn = real<ncclResult_t (*)(const void*, void*, size_t, ncclDataType_t, int, ncclComm_t, hipStream_t)>("ncclBroadcast");
    const ncclResult_t r = unrecorded(fn, send, recv, count, type, root, comm, groupStream(s, send, recv));
    groupEnd();
    return r;
}

ncclResult_t ncclSend(const void* send, size_t count, ncclDataType_t type, int peer, ncclComm_t comm, hipStream_t s) {
    static auto fn = real<ncclResult_t (*)(const void*, size_t, ncclDataType_t, int, ncclComm_t, hipStream_t)>("ncclSend");
    const ncclResult_t r = unrecorded(fn, send, count, type, peer, comm, groupStream(s, send, nullptr));
    groupEnd();
    return r;
}

ncclResult_t ncclRecv(void* recv, size_t count, ncclDataType_t type, int peer, ncclComm_t comm, hipStream_t s) {
    static auto fn = real<ncclResult_t (*)(void*, size_t, ncclDataType_t, int, ncclComm_t, hipStream_t)>("ncclRecv");
    const ncclResult_t r = unrecorded(fn, recv, count, type, peer, comm, groupStream(s, recv, nullptr));
    groupEnd();
    return r;
}
}
#endif
