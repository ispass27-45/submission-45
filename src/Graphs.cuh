#ifndef FIDESLIB_GRAPHS_CUH
#define FIDESLIB_GRAPHS_CUH

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace FIDESlib::graphs {

struct Region {
    char* base = nullptr;
    size_t reserved = 0, chunk = 0, mapped = 0, used = 0;
    std::vector<hipMemGenericAllocationHandle_t> chunks;
    std::vector<int> access;
};

struct Entry {
    hipGraphExec_t exec = nullptr;
    hipStream_t stream = nullptr;
    int device = 0;
    std::recursive_mutex mu;
    bool shared = false;
    Region scratch;
    Region tables;
    Region ghost;
    bool ghosting = false;

    uint32_t* patchAt = nullptr;
    uint16_t* patchFrom = nullptr;
    int patches = 0, width = 0;
    std::vector<char> staging;
    std::vector<bool> written;
    std::vector<void*> kept;

    struct Freed {
        void* p;
        size_t bytes;
        std::vector<hipGraphNode_t> last;
    };

    std::vector<Freed> freed;
    int errors = 0;

    std::vector<hipStream_t> order;
    std::map<hipStream_t, std::vector<const void*>> owners;
    std::vector<hipEvent_t> external;
    bool joinsDevice = false;
    bool rooting = false;
    hipStream_t ccl = nullptr;
    std::vector<hipGraph_t> children;
    hipGraphNode_t lastCcl = nullptr;

    struct Sync {
        hipGraphNode_t node;
        size_t before;
    };

    std::vector<Sync> notifies, polls;
    std::vector<hipEvent_t> marks;
    hipEvent_t done = nullptr;

    hipGraph_t graph = nullptr;
    std::map<hipStream_t, std::vector<hipGraphNode_t>> streamNodes;
    std::map<hipEvent_t, std::vector<hipGraphNode_t>> eventNodes;

    struct Stamp {
        int lane;
        uint32_t seq;
        std::vector<uint32_t> clock;
    };

    std::unordered_map<hipGraphNode_t, Stamp> stamps;
    std::map<hipStream_t, int> lanes;
    std::vector<uint32_t> laneSeq;
    hipGraphNode_t barrier = nullptr;
    std::deque<std::vector<char>> hostCopies;
    ~Entry();
};

bool building();

void build(Entry& entry, const std::function<void()>& body, bool shared = false);

void build(const std::vector<Entry*>& entries, const std::vector<int>& devices, const std::function<void()>& body, bool shared, const std::function<void(int)>& root);

void launch(Entry& entry, const std::vector<hipStream_t>& with, const std::function<void(hipStream_t)>& bind);

void noteStream(const void* owner, hipStream_t s);

void dropOwned(Entry& entry, const std::vector<const void*>& mine);

void bindSlots(Entry& entry, const std::vector<void*>& slots, int width);
void patch(Entry& entry, hipStream_t s, const std::vector<void**>& tables);

void syncKernel(bool poll);

void* alloc(size_t bytes, hipStream_t s);
void free(void* p, size_t bytes, hipStream_t s);
void* constant(size_t bytes);

bool isTable(const void* p);

class Lazy {
  public:
    Lazy();
    ~Lazy();
};

class Ghost {
  public:
    Ghost();
    ~Ghost();
};
}

#endif
