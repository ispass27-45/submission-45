#include "common/model.hpp"

#include <stdexcept>

namespace resnet20 {

namespace {

std::vector<ConvSpec> MakeConvSpecs() {
    std::vector<ConvSpec> specs = { { "conv1", ConvKind::Stem, 3, 16, 32 } };

    const struct {
        const char* name;
        size_t channels;
        size_t width;
    } stages[] = { { "layer1", 16, 32 }, { "layer2", 32, 16 }, { "layer3", 64, 8 } };

    for (const auto& stage : stages) {
        for (size_t block = 0; block < 3; ++block) {
            const std::string prefix = std::string(stage.name) + "." + std::to_string(block);
            if (stage.channels > 16 && block == 0) {
                const size_t in = stage.channels / 2;
                specs.push_back({ prefix + ".conv1", ConvKind::Strided, in, stage.channels, stage.width * 2 });
                specs.push_back({ prefix + ".downsample", ConvKind::Shortcut, in, stage.channels, stage.width * 2 });
            } else {
                specs.push_back({ prefix + ".conv1", ConvKind::Same, stage.channels, stage.channels, stage.width });
            }
            specs.push_back({ prefix + ".conv2", ConvKind::Same, stage.channels, stage.channels, stage.width });
        }
    }
    return specs;
}

const Tensor& Require(const std::map<std::string, Tensor>& tensors, const std::string& name) {
    const auto it = tensors.find(name);
    if (it == tensors.end())
        throw std::runtime_error("the model has no " + name);
    return it->second;
}

void CheckShape(const Tensor& t, const std::vector<size_t>& shape, const std::string& name) {
    if (t.shape != shape)
        throw std::runtime_error(name + " does not have the shape of ResNet-20");
}

}

const std::vector<ConvSpec>& GetConvSpecs() {
    static const std::vector<ConvSpec> specs = MakeConvSpecs();
    return specs;
}

std::vector<int> GetTapRotations(const ConvSpec& spec) {
    if (spec.kind == ConvKind::Shortcut)
        return { 0 };
    const int w = static_cast<int>(spec.width);
    return { -w - 1, -w, -w + 1, -1, 0, 1, w - 1, w, w + 1 };
}

int GetDiagonalStride(const ConvSpec& spec) {
    const int block = static_cast<int>(spec.width * spec.width);

    return spec.kind == ConvKind::Stem ? block : -block;
}

int GetDiagonalCount(const ConvSpec& spec) {
    return static_cast<int>(spec.kind == ConvKind::Stem ? spec.outChannels : spec.inChannels);
}

std::array<int, 3> DownsampleSpec::GetFinalRotations() const {
    const int gathered = static_cast<int>(channels * GetOutBlock());
    return { -GetChannelStep() * static_cast<int>(channels), -gathered, -2 * gathered };
}

std::vector<int> DownsampleSpec::GetColumnSteps() const {
    std::vector<int> steps;
    for (size_t s = 1; s < width / 2; s *= 2)
        steps.push_back(static_cast<int>(s));
    return steps;
}

const std::array<DownsampleSpec, 2>& GetDownsampleSpecs() {
    static const std::array<DownsampleSpec, 2> specs = { DownsampleSpec{ 32, 32 }, DownsampleSpec{ 16, 64 } };
    return specs;
}

Model Model::Load(const std::filesystem::path& path) {
    const auto tensors = ReadTensors(path);
    Model model;
    for (const auto& spec : GetConvSpecs()) {
        const size_t k = spec.kind == ConvKind::Shortcut ? 1 : 3;
        Conv conv{ spec, Require(tensors, spec.name + ".weight"), Require(tensors, spec.name + ".bias"), Require(tensors, spec.name + ".scale").At(0) };
        CheckShape(conv.weight, { spec.outChannels, spec.inChannels, k, k }, spec.name + ".weight");
        CheckShape(conv.bias, { spec.outChannels }, spec.name + ".bias");
        model.m_convs.emplace(spec.name, std::move(conv));
    }
    model.m_fcWeight = Require(tensors, "fc.weight");
    model.m_fcBias = Require(tensors, "fc.bias");
    CheckShape(model.m_fcWeight, { 10, 64 }, "fc.weight");
    model.m_reluDegree = static_cast<uint32_t>(Require(tensors, "relu.degree").At(0));
    for (size_t c = 0; c < 3; ++c) {
        model.m_mean[c] = Require(tensors, "input.mean").At(c);
        model.m_std[c] = Require(tensors, "input.std").At(c);
    }
    return model;
}

}
