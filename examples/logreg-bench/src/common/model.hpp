#ifndef LOGREG_COMMON_MODEL_HPP
#define LOGREG_COMMON_MODEL_HPP

#include <vector>

#include "common/dataset.hpp"
#include "common/packing.hpp"

namespace logreg::model {

inline constexpr double SigmoidC0 = 0.5;
inline constexpr double SigmoidC1 = 0.15;
inline constexpr double SigmoidC3 = -0.0015;

inline constexpr size_t ReferenceIterations = 30;

double Sigmoid(double z);
double LearningRate(size_t iteration);

bool BootstrapsAfter(size_t iteration);

std::vector<double> Train(const Dataset& dataset, const Packing& packing, size_t iterations);
std::vector<double> Predict(const Dataset& dataset, const std::vector<double>& weights);

double Accuracy(const std::vector<double>& predictions, const std::vector<double>& labels);

}

#endif
