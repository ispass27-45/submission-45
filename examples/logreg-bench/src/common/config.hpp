#ifndef LOGREG_COMMON_CONFIG_HPP
#define LOGREG_COMMON_CONFIG_HPP

#include <cstdint>
#include <string>
#include <vector>

#include <fideslib.hpp>

namespace logreg {

enum class BootstrapKind { Dense, SSE };

struct Config {
    std::string name;
    uint32_t logRing;
    BootstrapKind bootstrap;
    std::vector<int> devices;

    std::string GetDataName() const;
};

const std::vector<Config>& GetConfigs();

const Config& FindConfig(const std::string& name);

namespace Parameters {
inline constexpr uint32_t ScaleModSize = 50;
inline constexpr uint32_t FirstModSize = 55;
inline const std::vector<uint32_t> LevelBudget = { 2, 2 };
inline const std::vector<uint32_t> BsgsDims = { 16, 16 };
}

struct Scheme {
    uint32_t ringDim;
    uint32_t slots;
    uint32_t bootstrapLevels;
    uint32_t depth;

    uint32_t numLargeDigits;
    fideslib::SecretKeyDist secretKeyDist;

    static Scheme FromConfig(const Config& config);

    uint32_t GetTrainDataLevel() const;

    uint32_t GetTrainLabelLevel() const;

    uint32_t GetInferLevel() const;
};

}

#endif
