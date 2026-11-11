#ifndef FIDESLIB_CKKS_OPGRAPHS_CUH
#define FIDESLIB_CKKS_OPGRAPHS_CUH

#include "CKKS/LimbPartition.cuh"
#include "forwardDefs.cuh"

#include <cstdint>
#include <functional>
#include <vector>

namespace FIDESlib::CKKS {

bool opGraph(Ciphertext& a, const Ciphertext* b, std::vector<int64_t> key, const std::function<void(Ciphertext&, const Ciphertext*)>& op);

void dropGraphs(const ContextData* cc);

struct KeySwitchInline {
    bool saved = GRAPH_CAPTURE;

    KeySwitchInline() {
        GRAPH_CAPTURE = false;
    }

    ~KeySwitchInline() {
        GRAPH_CAPTURE = saved;
    }
};
}

#endif
