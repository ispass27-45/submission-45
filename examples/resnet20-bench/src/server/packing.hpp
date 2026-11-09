#ifndef RESNET20_SERVER_PACKING_HPP
#define RESNET20_SERVER_PACKING_HPP

#include <vector>

#include "common/model.hpp"

namespace resnet20::server {

using SlotVector = std::vector<double>;

struct PackedConv {

    std::vector<std::vector<SlotVector>> weights;

    std::vector<SlotVector> biases;

    SlotVector stemMask;
    size_t slots;
};

PackedConv PackConv(const Conv& conv, double factor);

struct PackedDownsample {
    SlotVector firstHalf;
    SlotVector secondHalf;
    std::vector<SlotVector> columns;
    std::vector<SlotVector> rows;
    std::vector<SlotVector> channels;
    size_t slots;
};

PackedDownsample PackDownsample(const DownsampleSpec& spec, double factor);

struct PackedClassifier {

    std::vector<SlotVector> weights;
    SlotVector bias;
};

PackedClassifier PackClassifier(const Model& model);

}

#endif
