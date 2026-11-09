#ifndef RESNET20_COMMON_TENSORS_HPP
#define RESNET20_COMMON_TENSORS_HPP

#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace resnet20 {

struct Tensor {
    std::vector<size_t> shape;
    std::vector<double> data;

    double At(size_t i) const {
        return data.at(i);
    }

    double At(size_t i, size_t j) const {
        return data.at(i * shape.at(1) + j);
    }

    double At(size_t i, size_t j, size_t k, size_t l) const {
        return data.at(((i * shape.at(1) + j) * shape.at(2) + k) * shape.at(3) + l);
    }
};

std::map<std::string, Tensor> ReadTensors(const std::filesystem::path& path);
void WriteTensors(const std::filesystem::path& path, const std::map<std::string, Tensor>& tensors);

}

#endif
