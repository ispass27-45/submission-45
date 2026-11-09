#include "common/config.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

#include <openfhe.h>

namespace resnet20 {

namespace {

const std::vector<Config> Configs = {
    { "n16-sse", 16, { 0 } },
    { "n17-sse", 17, { 0 } },
};

constexpr uint32_t DownsampleLevels = 6;

}

std::string Scheme::GetDataName() const {
    return "n" + std::to_string(std::bit_width(ringDim) - 1) + "-depth" + std::to_string(depth);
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

Scheme Scheme::FromConfig(const Config& config, uint32_t reluDegree) {

    const uint32_t bootstrapLevels = lbcrypto::FHECKKSRNS::GetBootstrapDepth(Parameters::LevelBudget, lbcrypto::SPARSE_TERNARY) - 1;

    const uint32_t reluLevels = lbcrypto::GetMultiplicativeDepthByCoeffVector(std::vector<double>(reluDegree + 1, 1.0), true);

    const uint32_t segmentLevels = std::max(reluLevels + 1, DownsampleLevels);
    return {
        .ringDim = 1u << config.logRing,
        .bootstrapLevels = bootstrapLevels,
        .segmentLevels = segmentLevels,

        .depth = bootstrapLevels + 1 + segmentLevels,
    };
}

}
