#ifndef RESNET20_COMMON_CIFAR_HPP
#define RESNET20_COMMON_CIFAR_HPP

#include <filesystem>
#include <vector>

#include "common/model.hpp"

namespace resnet20 {

struct CifarImage {
    std::vector<double> pixels;
    int label;
};

size_t CountCifarImages(const std::filesystem::path& path);

std::vector<CifarImage> LoadCifarImages(const std::filesystem::path& path, const std::vector<size_t>& indices);

std::vector<double> ToSlots(const CifarImage& image, const Model& model);

}

#endif
