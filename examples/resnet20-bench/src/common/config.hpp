#ifndef RESNET20_COMMON_CONFIG_HPP
#define RESNET20_COMMON_CONFIG_HPP

#include <cstdint>
#include <string>
#include <vector>

#include <fideslib.hpp>

namespace resnet20 {

struct Config {
    std::string name;
    uint32_t logRing;
    std::vector<int> devices;
};

const std::vector<Config>& GetConfigs();

const Config& FindConfig(const std::string& name);

namespace Parameters {
inline constexpr uint32_t ScaleModSize = 52;
inline constexpr uint32_t FirstModSize = 56;
inline constexpr uint32_t NumLargeDigits = 3;
inline const std::vector<uint32_t> LevelBudget = { 3, 3 };
inline const std::vector<uint32_t> BsgsDims = { 16, 16 };

inline constexpr uint32_t Slots = 1 << 14;
}

struct Scheme {
    uint32_t ringDim;
    uint32_t bootstrapLevels;

    uint32_t segmentLevels;
    uint32_t depth;

    static Scheme FromConfig(const Config& config, uint32_t reluDegree);

    std::string GetDataName() const;

    uint32_t GetInputLevel() const {
        return depth - 2;
    }
};

}

#endif
