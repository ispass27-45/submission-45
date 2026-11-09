#include "common/dataset.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace logreg {

Dataset Dataset::LoadCsv(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("cannot read " + path.string());

    Dataset dataset;
    for (std::string line; std::getline(file, line);) {
        std::vector<double> values;
        std::stringstream cells(line);
        for (std::string cell; std::getline(cells, cell, ',');)
            values.push_back(std::stod(cell));
        dataset.labels.push_back(values.back());
        values.pop_back();
        dataset.features.push_back(std::move(values));
    }
    if (dataset.GetSize() == 0)
        throw std::runtime_error(path.string() + " is empty");
    return dataset;
}

Mnist Mnist::Load(const std::filesystem::path& dir) {
    return { Dataset::LoadCsv(dir / "mnist_train.csv"), Dataset::LoadCsv(dir / "mnist_test.csv") };
}

}
