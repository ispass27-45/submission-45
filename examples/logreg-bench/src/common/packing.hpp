#ifndef LOGREG_COMMON_PACKING_HPP
#define LOGREG_COMMON_PACKING_HPP

#include <vector>

#include "common/dataset.hpp"

namespace logreg {

class Packing {
  public:
    Packing(size_t features, size_t slots);

    size_t GetFeatures() const {
        return m_features;
    }

    size_t GetCols() const {
        return m_cols;
    }

    size_t GetRows() const {
        return m_rows;
    }

    size_t GetSlots() const {
        return m_slots;
    }

    size_t GetCiphertextCount(size_t samples) const;

    size_t GetSamplesIn(size_t ciphertext, size_t samples) const;

    std::vector<std::vector<double>> PackFeatures(const Dataset& dataset) const;
    std::vector<std::vector<double>> PackLabels(const Dataset& dataset) const;

    std::vector<double> PackWeights(const std::vector<double>& weights) const;
    std::vector<double> UnpackPredictions(const std::vector<std::vector<double>>& ciphertexts, size_t samples) const;

  private:
    size_t m_features;
    size_t m_cols;
    size_t m_rows;
    size_t m_slots;
};

}

#endif
