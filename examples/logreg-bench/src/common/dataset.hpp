#ifndef LOGREG_COMMON_DATASET_HPP
#define LOGREG_COMMON_DATASET_HPP

#include <filesystem>
#include <vector>

namespace logreg {

struct Dataset {
    std::vector<std::vector<double>> features;
    std::vector<double> labels;

    size_t GetSize() const {
        return labels.size();
    }

    size_t GetFeatureCount() const {
        return features.front().size();
    }

    static Dataset LoadCsv(const std::filesystem::path& path);
};

struct Mnist {
    Dataset train;
    Dataset test;

    static Mnist Load(const std::filesystem::path& dir);
};

}

#endif
