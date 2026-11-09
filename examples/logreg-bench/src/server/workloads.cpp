#include "server/workloads.hpp"

namespace logreg::server {

void RunTraining(const Workload& workload, size_t iterations) {
    const auto features = workload.session.Upload(workload.data.TrainFeaturesFile());
    const auto labels = workload.session.Upload(workload.data.TrainLabelsFile());
    const Ciphertext initial = workload.session.Upload(workload.data.InitialWeightsFile()).at(0);

    Ciphertext weights;
    workload.benchmark.Run(
        "train",
        iterations,
        [&] { weights = initial->Clone(); },
        [&] {
            for (size_t it = 0; it < iterations; ++it)
                workload.model.TrainIteration(features, labels, weights, it);
        });

    WriteCiphertexts(workload.results.TrainedWeightsFile(), { workload.session.Download(weights) });
    workload.results.WriteIterations(iterations);
}

void RunInference(const Workload& workload) {
    const auto features = workload.session.Upload(workload.data.TestFeaturesFile());
    const Ciphertext weights = workload.session.Upload(workload.data.TestWeightsFile()).at(0);

    std::vector<Ciphertext> predictions;
    workload.benchmark.Run(
        "infer",
        features.size(),
        [&] { predictions.assign(features.size(), nullptr); },
        [&] {
            for (size_t i = 0; i < features.size(); ++i)
                predictions[i] = workload.model.Predict(features[i], weights);
        });

    std::vector<OpenFHECiphertext> host;
    for (const auto& ct : predictions)
        host.push_back(workload.session.Download(ct));
    WriteCiphertexts(workload.results.PredictionsFile(), host);
}

}
