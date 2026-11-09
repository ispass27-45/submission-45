#include "common/packing.hpp"

#include <algorithm>
#include <bit>

namespace logreg {

Packing::Packing(size_t features, size_t slots) : m_features(features), m_cols(std::bit_ceil(features)), m_rows(slots / m_cols), m_slots(slots) {
}

size_t Packing::GetCiphertextCount(size_t samples) const {
    return (samples + m_rows - 1) / m_rows;
}

size_t Packing::GetSamplesIn(size_t ciphertext, size_t samples) const {
    return std::min(m_rows, samples - ciphertext * m_rows);
}

std::vector<std::vector<double>> Packing::PackFeatures(const Dataset& dataset) const {
    std::vector<std::vector<double>> packed(GetCiphertextCount(dataset.GetSize()), std::vector<double>(m_slots, 0.0));
    for (size_t i = 0; i < dataset.GetSize(); ++i) {
        auto row = packed[i / m_rows].begin() + static_cast<std::ptrdiff_t>((i % m_rows) * m_cols);
        std::copy(dataset.features[i].begin(), dataset.features[i].end(), row);
    }
    return packed;
}

std::vector<std::vector<double>> Packing::PackLabels(const Dataset& dataset) const {
    std::vector<std::vector<double>> packed(GetCiphertextCount(dataset.GetSize()), std::vector<double>(m_slots, 0.0));
    for (size_t i = 0; i < dataset.GetSize(); ++i)
        packed[i / m_rows][(i % m_rows) * m_cols] = dataset.labels[i];
    return packed;
}

std::vector<double> Packing::PackWeights(const std::vector<double>& weights) const {
    std::vector<double> packed(m_rows * m_cols, 0.0);
    for (size_t r = 0; r < m_rows; ++r)
        std::copy(weights.begin(), weights.end(), packed.begin() + static_cast<std::ptrdiff_t>(r * m_cols));
    return packed;
}

std::vector<double> Packing::UnpackPredictions(const std::vector<std::vector<double>>& ciphertexts, size_t samples) const {
    std::vector<double> predictions;
    for (size_t ct = 0; ct < ciphertexts.size(); ++ct)
        for (size_t r = 0; r < GetSamplesIn(ct, samples); ++r)
            predictions.push_back(ciphertexts[ct][r * m_cols]);
    return predictions;
}

}
