#ifndef RESNET20_COMMON_MODEL_HPP
#define RESNET20_COMMON_MODEL_HPP

#include <array>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "common/tensors.hpp"

namespace resnet20 {

enum class ConvKind {
    Stem,
    Same,
    Strided,
    Shortcut
};

struct ConvSpec {
    std::string name;
    ConvKind kind;
    size_t inChannels;
    size_t outChannels;
    size_t width;
};

const std::vector<ConvSpec>& GetConvSpecs();

std::vector<int> GetTapRotations(const ConvSpec& spec);

int GetDiagonalStride(const ConvSpec& spec);
int GetDiagonalCount(const ConvSpec& spec);

struct DownsampleSpec {
    size_t width;
    size_t channels;

    size_t GetOutRows() const {
        return width / 2;
    }

    size_t GetBlock() const {
        return width * width;
    }

    size_t GetOutBlock() const {
        return width * width / 4;
    }

    size_t GetFullSlots() const {
        return channels * GetBlock();
    }

    int GetRowStep() const {
        return static_cast<int>(2 * width - width / 2);
    }

    int GetChannelStep() const {
        return -static_cast<int>(GetBlock() - GetOutBlock());
    }

    std::array<int, 3> GetFinalRotations() const;

    std::vector<int> GetColumnSteps() const;
};

const std::array<DownsampleSpec, 2>& GetDownsampleSpecs();

struct Conv {
    ConvSpec spec;
    Tensor weight;
    Tensor bias;
    double scale;
};

inline constexpr size_t ClassCount = 10;

class Model {
  public:
    static Model Load(const std::filesystem::path& path);

    const Conv& GetConv(const std::string& name) const {
        return m_convs.at(name);
    }

    const Tensor& GetFcWeight() const {
        return m_fcWeight;
    }

    const Tensor& GetFcBias() const {
        return m_fcBias;
    }

    uint32_t GetReluDegree() const {
        return m_reluDegree;
    }

    const std::array<double, 3>& GetInputMean() const {
        return m_mean;
    }

    const std::array<double, 3>& GetInputStd() const {
        return m_std;
    }

  private:
    std::map<std::string, Conv> m_convs;
    Tensor m_fcWeight;
    Tensor m_fcBias;
    uint32_t m_reluDegree = 0;
    std::array<double, 3> m_mean{};
    std::array<double, 3> m_std{};
};

}

#endif
