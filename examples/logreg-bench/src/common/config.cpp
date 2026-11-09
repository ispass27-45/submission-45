#include "common/config.hpp"

#include <stdexcept>

#include <openfhe.h>

namespace logreg {

namespace {

constexpr uint32_t TrainLevels = 9;

constexpr uint32_t InferLevels = 4;

const std::vector<Config> Configs = {
    { "n16-dense", 16, BootstrapKind::Dense, { 0 } },
    { "n16-sse", 16, BootstrapKind::SSE, { 0 } },
    { "n17-dense", 17, BootstrapKind::Dense, { 0 } },
    { "n17-sse", 17, BootstrapKind::SSE, { 0 } },
};

}

std::string Config::GetDataName() const {
    return "n" + std::to_string(logRing) + (bootstrap == BootstrapKind::SSE ? "-sse" : "-dense");
}

const std::vector<Config>& GetConfigs() {
    return Configs;
}

const Config& FindConfig(const std::string& name) {
    for (const auto& config : Configs)
        if (config.name == name)
            return config;
    throw std::invalid_argument("unknown config " + name);
}

Scheme Scheme::FromConfig(const Config& config) {
    const bool sse = config.bootstrap == BootstrapKind::SSE;
    const auto openfheDist = sse ? lbcrypto::SPARSE_TERNARY : lbcrypto::UNIFORM_TERNARY;

    const uint32_t bootstrapLevels = lbcrypto::FHECKKSRNS::GetBootstrapDepth(Parameters::LevelBudget, openfheDist) - 1;
    const uint32_t ringDim = 1u << config.logRing;
    return {
        .ringDim = ringDim,
        .slots = ringDim / 2,
        .bootstrapLevels = bootstrapLevels,
        .depth = bootstrapLevels + TrainLevels,
        .numLargeDigits = sse ? 3u : 4u,
        .secretKeyDist = sse ? fideslib::SPARSE_ENCAPSULATED : fideslib::UNIFORM_TERNARY,
    };
}

uint32_t Scheme::GetTrainDataLevel() const {
    return depth - TrainLevels;
}

uint32_t Scheme::GetTrainLabelLevel() const {
    return depth - TrainLevels + 2;
}

uint32_t Scheme::GetInferLevel() const {
    return depth - InferLevels;
}

}
