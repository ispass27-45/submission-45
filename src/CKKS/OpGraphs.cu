#include "CKKS/OpGraphs.cuh"

#include "CKKS/Bootstrap.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "Graphs.cuh"

#include <cstring>
#include <map>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace FIDESlib::CKKS {
namespace {
constexpr int POLYS = 4;

struct OpGraph {
    explicit OpGraph(size_t n) : e(n), sync(n) {
    }

    ~OpGraph() {
        e.clear();
        for (auto& sy : sync)
            free_capture_sync(sy);
    }

    std::vector<graphs::Entry> e;
    std::vector<CaptureSync> sync;
    int outLevel = 0, noiseLevel = 0, slots = 0;
    double noiseFactor = 0;
    bool swapped[2] = {};
};

std::map<std::tuple<const ContextData*, KeyHash, std::vector<int64_t>>, OpGraph*> opGraphs;

void*& data(LimbImpl& l) {
    return std::visit([](auto& x) -> void*& { return reinterpret_cast<void*&>(x.v.data); }, l);
}

void*& aux(LimbImpl& l) {
    return std::visit([](auto& x) -> void*& { return reinterpret_cast<void*&>(x.aux.data); }, l);
}

std::vector<RNSPoly*> polys(Ciphertext& a, const Ciphertext* b) {
    std::vector<RNSPoly*> p = { &a.c0, &a.c1 };
    if (b && b != &a) {
        p.push_back(const_cast<RNSPoly*>(&b->c0));
        p.push_back(const_cast<RNSPoly*>(&b->c1));
    }
    return p;
}

Ciphertext* proxy(const Ciphertext& c) {
    auto* px = new Ciphertext(c.cc_);
    px->c0.grow(c.c0.getLevel());
    px->c1.grow(c.c1.getLevel());
    px->copyMetadata(c);
    return px;
}

OpGraph* buildOp(Ciphertext& a, const Ciphertext* b, const std::function<void(Ciphertext&, const Ciphertext*)>& op) {
    const std::vector<int>& devices = a.cc.GPUid;
    const size_t n = devices.size();
    auto* g = new OpGraph(n);
    std::vector<std::vector<void*>> slots(n, std::vector<void*>(2 * POLYS * MAXP, nullptr));
    KeySwitchInline inl;
    std::vector<const void*> mine;
    std::vector<graphs::Entry*> entries;
    for (auto& e : g->e)
        entries.push_back(&e);
    const bool sync = n > 1 && (MEMCPY_PEER || PEER_ACCESS);
    if (sync)
        stream_build_sync(g->sync, devices);
    try {
        graphs::build(
            entries,
            devices,
            [&] {
                Ciphertext *px, *py = nullptr;
                {
                    graphs::Ghost ghost;
                    px = proxy(a);
                    if (b)
                        py = b == &a ? px : proxy(*b);
                }
                auto p = polys(*px, py);
                for (RNSPoly* q : p)
                    for (size_t d = 0; d < n; ++d)
                        mine.push_back(&q->GPU[d].s);
                for (size_t d = 0; d < n; ++d)
                    for (size_t k = 0; k < p.size(); ++k)
                        for (size_t i = 0; i < p[k]->GPU[d].limb.size(); ++i) {
                            slots[d][2 * k * MAXP + i] = data(p[k]->GPU[d].limb[i]);
                            slots[d][(2 * k + 1) * MAXP + i] = aux(p[k]->GPU[d].limb[i]);
                        }
                op(*px, py);
                g->outLevel = px->c0.getLevel();
                g->noiseLevel = px->NoiseLevel;
                g->noiseFactor = px->NoiseFactor;
                g->slots = px->slots;
                bool first[2] = { true, true };
                for (size_t d = 0; d < n; ++d)
                    for (int k = 0; k < 2; ++k) {
                        auto& limb = p[k]->GPU[d].limb;
                        for (size_t i = 0; i < limb.size(); ++i) {
                            const bool swapped = data(limb[i]) == slots[d][(2 * k + 1) * MAXP + i] && aux(limb[i]) == slots[d][2 * k * MAXP + i];
                            if (!swapped && data(limb[i]) != slots[d][2 * k * MAXP + i])
                                throw std::runtime_error("graph build: the op left its output in other buffers");
                            if (!first[k] && swapped != g->swapped[k])
                                throw std::runtime_error("graph build: the op swapped some limbs only");
                            g->swapped[k] = swapped;
                            first[k] = false;
                        }
                    }

                px->cc_.reset();
                if (py)
                    py->cc_.reset();
            },
            true,
            [&](int i) {
                if (sync)
                    stream_sync_bump(g->sync[i]);
            });
    } catch (...) {
        if (sync)
            stream_build_sync_end(devices);
        delete g;
        throw;
    }
    if (sync)
        stream_build_sync_end(devices);
    for (size_t d = 0; d < n; ++d) {
        graphs::bindSlots(g->e[d], slots[d], MAXP);
        graphs::dropOwned(g->e[d], mine);
    }
    return g;
}
}

bool opGraph(Ciphertext& a, const Ciphertext* b, std::vector<int64_t> key, const std::function<void(Ciphertext&, const Ciphertext*)>& op) {
    if (!GRAPH_CAPTURE || graphs::building())
        return false;
    for (RNSPoly* p : polys(a, b))
        if (p->isModUp())
            return false;
    for (const Ciphertext* c : { static_cast<const Ciphertext*>(&a), b == &a ? nullptr : b }) {
        if (!c)
            continue;
        int64_t noise;
        std::memcpy(&noise, &c->NoiseFactor, sizeof noise);
        key.insert(key.end(), { c->c0.getLevel(), c->c1.getLevel(), c->NoiseLevel, noise, c->slots });
    }
    key.push_back(b == &a);
    OpGraph*& g = opGraphs[{ &a.cc, a.keyID, key }];
    if (!g)
        g = buildOp(a, b, op);

    int device;
    HIP_CHECK(hipGetDevice(&device));
    for (size_t d = 0; d < g->e.size(); ++d) {
        std::vector<hipStream_t> with;
        std::vector<void**> tables;
        for (RNSPoly* p : polys(a, b)) {
            with.push_back(p->GPU[d].s.handle());
            tables.push_back(p->GPU[d].limbptr.data);
            tables.push_back(p->GPU[d].auxptr.data);
        }
        HIP_CHECK(hipSetDevice(a.cc.GPUid[d]));
        graphs::launch(g->e[d], with, [&](hipStream_t s) { graphs::patch(g->e[d], s, tables); });
    }
    HIP_CHECK(hipSetDevice(device));
    a.c0.dropToLevel(g->outLevel);
    a.c1.dropToLevel(g->outLevel);
    for (int k = 0; k < 2; ++k) {
        if (!g->swapped[k])
            continue;
        for (auto& part : (k ? a.c1 : a.c0).GPU) {
            for (auto& l : part.limb)
                std::swap(data(l), aux(l));
            std::swap(part.limbptr.data, part.auxptr.data);
        }
    }
    a.NoiseLevel = g->noiseLevel;
    a.NoiseFactor = g->noiseFactor;
    a.slots = g->slots;
    return true;
}

void dropGraphs(const ContextData* cc) {
    for (auto it = opGraphs.begin(); it != opGraphs.end();)
        if (!cc || std::get<0>(it->first) == cc) {
            delete it->second;
            it = opGraphs.erase(it);
        } else
            ++it;
    dropBootstrapGraphs(cc);
}
}
