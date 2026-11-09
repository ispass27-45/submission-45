#include "common/model.hpp"

#include <algorithm>

namespace logreg::model {

namespace {

double PredictOne(const std::vector<double>& x, const std::vector<double>& weights) {
    double z = 0;
    for (size_t f = 0; f < x.size(); ++f)
        z += x[f] * weights[f];
    return Sigmoid(z);
}

}

double Sigmoid(double z) {
    return SigmoidC0 + SigmoidC1 * z + SigmoidC3 * z * z * z;
}

double LearningRate(size_t iteration) {
    return std::max(10.0 / static_cast<double>(iteration + 1), 0.005);
}

bool BootstrapsAfter(size_t iteration) {
    return iteration % 2 == 1;
}

std::vector<double> Train(const Dataset& dataset, const Packing& packing, size_t iterations) {
    std::vector<double> weights(packing.GetFeatures(), 0.0);
    for (size_t it = 0; it < iterations; ++it) {
        const size_t ct = it % packing.GetCiphertextCount(dataset.GetSize());
        const size_t first = ct * packing.GetRows();
        const size_t batch = packing.GetSamplesIn(ct, dataset.GetSize());

        std::vector<double> gradient(packing.GetFeatures(), 0.0);
        for (size_t i = first; i < first + batch; ++i) {
            const double error = PredictOne(dataset.features[i], weights) - dataset.labels[i];
            for (size_t f = 0; f < packing.GetFeatures(); ++f)
                gradient[f] += error * dataset.features[i][f];
        }
        const double step = LearningRate(it) / static_cast<double>(batch);
        for (size_t f = 0; f < packing.GetFeatures(); ++f)
            weights[f] -= step * gradient[f];
    }
    return weights;
}

std::vector<double> Predict(const Dataset& dataset, const std::vector<double>& weights) {
    std::vector<double> predictions;
    for (const auto& x : dataset.features)
        predictions.push_back(PredictOne(x, weights));
    return predictions;
}

double Accuracy(const std::vector<double>& predictions, const std::vector<double>& labels) {
    size_t correct = 0;
    for (size_t i = 0; i < labels.size(); ++i)
        correct += (predictions[i] >= 0.5) == (labels[i] == 1.0);
    return 100.0 * static_cast<double>(correct) / static_cast<double>(labels.size());
}

}
