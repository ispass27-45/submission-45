#include "server/packing.hpp"

#include <algorithm>
#include <array>

namespace resnet20::server {

namespace {

SlotVector BuildMask(size_t startPadding, size_t endPadding, size_t window, size_t length) {
    SlotVector mask(startPadding, 0.0);
    while (mask.size() < length - endPadding) {
        mask.insert(mask.end(), window, 1.0);
        mask.push_back(0.0);
    }
    mask.resize(length, 0.0);
    for (size_t i = 0; i < endPadding; ++i)
        mask[length - 1 - i] = 0.0;
    return mask;
}

std::array<SlotVector, 9> TapMasks(size_t w) {
    const size_t n = w * w;
    return { BuildMask(w + 1, 0, w - 1, n),
        BuildMask(w, 0, n, n),
        BuildMask(w, 0, w - 1, n),
        BuildMask(1, 0, w - 1, n),
        BuildMask(0, 0, n, n),
        BuildMask(0, 1, w - 1, n),
        BuildMask(1, w - 1, w - 1, n),
        BuildMask(0, w, n, n),
        BuildMask(0, w + 1, w - 1, n) };
}

SlotVector Roll(const SlotVector& v, long shift) {
    const long n = static_cast<long>(v.size());
    SlotVector rolled(v.size());
    for (long t = 0; t < n; ++t)
        rolled[static_cast<size_t>(((t + shift) % n + n) % n)] = v[static_cast<size_t>(t)];
    return rolled;
}

bool IsStridedPixel(size_t slot, size_t width) {
    return slot % 2 == 0 && slot % (2 * width) < width;
}

SlotVector KeepStridedPixels(SlotVector v, size_t width) {
    for (size_t t = 0; t < v.size(); ++t)
        if (!IsStridedPixel(t, width))
            v[t] = 0.0;
    return v;
}

SlotVector BlockConstant(const Tensor& values, size_t first, size_t count, size_t block, double factor) {
    SlotVector v(count * block);
    for (size_t c = 0; c < count; ++c)
        for (size_t p = 0; p < block; ++p)
            v[c * block + p] = factor * values.At(first + c);
    return v;
}

double Weight(const Conv& conv, size_t out, size_t in, size_t tap) {
    const size_t k = conv.weight.shape[3];
    return conv.weight.At(out, in, tap / k, tap % k);
}

PackedConv PackStem(const Conv& conv, double factor) {
    const size_t block = conv.spec.width * conv.spec.width;
    const size_t slots = conv.spec.outChannels * block;
    const auto masks = TapMasks(conv.spec.width);

    PackedConv packed{ .weights = { {} }, .slots = slots };
    for (size_t g = 0; g < conv.spec.outChannels; ++g) {
        for (size_t tap = 0; tap < 9; ++tap) {
            SlotVector v(slots, 0.0);
            for (size_t c = 0; c < conv.spec.inChannels; ++c)
                for (size_t p = 0; p < block; ++p)
                    v[c * block + p] = factor * Weight(conv, g, c, tap) * masks[tap][p];
            packed.weights[0].push_back(std::move(v));
        }
    }
    packed.biases = { BlockConstant(conv.bias, 0, conv.spec.outChannels, block, factor) };
    packed.stemMask = SlotVector(slots, 0.0);
    std::fill(packed.stemMask.begin(), packed.stemMask.begin() + static_cast<long>(block), 1.0);
    return packed;
}

PackedConv PackSame(const Conv& conv, double factor) {
    const size_t channels = conv.spec.inChannels;
    const size_t block = conv.spec.width * conv.spec.width;
    const auto masks = TapMasks(conv.spec.width);

    PackedConv packed{ .weights = { {} }, .slots = channels * block };
    for (size_t g = 0; g < channels; ++g) {
        for (size_t tap = 0; tap < 9; ++tap) {
            SlotVector v(packed.slots);
            for (size_t j = 0; j < channels; ++j)
                for (size_t p = 0; p < block; ++p)
                    v[j * block + p] = factor * Weight(conv, j, (j + g) % channels, tap) * masks[tap][p];
            packed.weights[0].push_back(Roll(v, static_cast<long>(block * g)));
        }
    }
    packed.biases = { BlockConstant(conv.bias, 0, channels, block, factor) };
    return packed;
}

PackedConv PackStrided(const Conv& conv, double factor) {
    const size_t in = conv.spec.inChannels;
    const size_t width = conv.spec.width;
    const size_t block = width * width;
    const size_t half = in * block;
    const bool pointwise = conv.spec.kind == ConvKind::Shortcut;
    const size_t taps = pointwise ? 1 : 9;
    const auto masks = TapMasks(width);

    PackedConv packed{ .weights = { {}, {} }, .slots = half };
    for (size_t g = 0; g < in; ++g) {
        for (size_t tap = 0; tap < taps; ++tap) {
            SlotVector v(2 * half, 0.0);
            for (size_t j = 0; j < 2 * in; ++j)
                for (size_t p = 0; p < block; ++p)
                    if (IsStridedPixel(j * block + p, width))
                        v[j * block + p] = factor * Weight(conv, j, (j + g) % in, tap) * (pointwise ? 1.0 : masks[tap][p]);
            SlotVector folded(half);
            for (size_t t = 0; t < half; ++t)
                folded[t] = v[t] + v[(t + half - 1) % (2 * half)];
            packed.weights[0].push_back(KeepStridedPixels(Roll(folded, static_cast<long>(block * g)), width));
            packed.weights[1].push_back(KeepStridedPixels(Roll(folded, static_cast<long>(block * g) - 1), width));
        }
    }
    packed.biases = { KeepStridedPixels(BlockConstant(conv.bias, 0, in, block, factor), width), KeepStridedPixels(BlockConstant(conv.bias, in, in, block, factor), width) };
    return packed;
}

}

PackedConv PackConv(const Conv& conv, double factor) {
    switch (conv.spec.kind) {
    case ConvKind::Stem: return PackStem(conv, factor);
    case ConvKind::Same: return PackSame(conv, factor);
    default: return PackStrided(conv, factor);
    }
}

PackedDownsample PackDownsample(const DownsampleSpec& spec, double factor) {
    const size_t slots = spec.GetFullSlots();
    const size_t block = spec.GetBlock();
    PackedDownsample packed{ .slots = slots };

    packed.firstHalf = SlotVector(slots, 0.0);
    packed.secondHalf = SlotVector(slots, 0.0);
    for (size_t t = 0; t < slots; ++t)
        (t < slots / 2 ? packed.firstHalf : packed.secondHalf)[t] = 1.0;

    for (int step : spec.GetColumnSteps()) {
        if (step == 1)
            continue;
        SlotVector v(slots);
        for (size_t t = 0; t < slots; ++t)
            v[t] = t % (2 * static_cast<size_t>(step)) < static_cast<size_t>(step) ? 1.0 : 0.0;
        packed.columns.push_back(std::move(v));
    }

    for (size_t i = 0; i < spec.GetOutRows(); ++i) {
        SlotVector v(slots, 0.0);
        for (size_t b = 0; b < slots / block; ++b)
            for (size_t q = 0; q < spec.GetOutRows(); ++q)
                v[b * block + i * spec.GetOutRows() + q] = 1.0;
        packed.rows.push_back(std::move(v));
    }

    for (size_t c = 0; c < spec.channels; ++c) {
        SlotVector v(slots, 0.0);
        for (size_t p = 0; p < spec.GetOutBlock(); ++p)
            v[c * block + p] = factor;
        packed.channels.push_back(std::move(v));
    }
    return packed;
}

PackedClassifier PackClassifier(const Model& model) {
    constexpr size_t Channels = 64, Pixels = 64;
    PackedClassifier packed{ .weights = {}, .bias = SlotVector(Channels * Pixels, 0.0) };
    for (size_t j = 0; j < ClassCount; ++j) {
        SlotVector v(Channels * Pixels, 0.0);
        for (size_t c = 0; c < Channels; ++c)
            v[c * Pixels + j] = model.GetFcWeight().At(j, c) / Pixels;
        packed.weights.push_back(std::move(v));
        packed.bias[j] = model.GetFcBias().At(j);
    }
    return packed;
}

}
