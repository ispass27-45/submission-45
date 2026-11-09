#include "client/verify.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "common/model.hpp"
#include "common/packing.hpp"

namespace logreg::client {

namespace {

constexpr double MaxAccuracyLoss = 1.0;

class Decryptor {
  public:
    Decryptor(const FidesContext& context, const FidesSecretKey& key)
    : m_context(std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>>(context->cpu)), m_key(std::any_cast<lbcrypto::PrivateKey<lbcrypto::DCRTPoly>>(key->pimpl)) {
    }

    std::vector<double> Decrypt(const OpenFHECiphertext& ct) const {
        lbcrypto::Plaintext pt;
        m_context->Decrypt(m_key, ct, &pt);
        return pt->GetRealPackedValue();
    }

  private:
    lbcrypto::CryptoContext<lbcrypto::DCRTPoly> m_context;
    lbcrypto::PrivateKey<lbcrypto::DCRTPoly> m_key;
};

double MaxDifference(const std::vector<double>& a, const std::vector<double>& b) {
    double difference = 0;
    for (size_t i = 0; i < b.size(); ++i)
        difference = std::max(difference, std::abs(a[i] - b[i]));
    return difference;
}

Verification VerifyTraining(const Mnist& mnist, const Packing& packing, const Decryptor& decryptor, const ResultDir& results) {
    auto weights = decryptor.Decrypt(ReadCiphertexts(results.TrainedWeightsFile()).at(0));
    weights.resize(packing.GetFeatures());
    const auto expected = model::Train(mnist.train, packing, results.ReadIterations());
    return {
        .phase = "train",
        .maxError = MaxDifference(weights, expected),
        .accuracy = model::Accuracy(model::Predict(mnist.test, weights), mnist.test.labels),
        .plaintextAccuracy = model::Accuracy(model::Predict(mnist.test, expected), mnist.test.labels),
    };
}

Verification VerifyInference(const Mnist& mnist, const Packing& packing, const Decryptor& decryptor, const ResultDir& results) {
    std::vector<std::vector<double>> slots;
    for (const auto& ct : ReadCiphertexts(results.PredictionsFile()))
        slots.push_back(decryptor.Decrypt(ct));
    const auto predictions = packing.UnpackPredictions(slots, mnist.test.GetSize());
    if (predictions.size() != mnist.test.GetSize())
        throw std::runtime_error(results.PredictionsFile().string() + " does not hold the test set");
    const auto expected = model::Predict(mnist.test, model::Train(mnist.train, packing, model::ReferenceIterations));
    return {
        .phase = "infer",
        .maxError = MaxDifference(predictions, expected),
        .accuracy = model::Accuracy(predictions, mnist.test.labels),
        .plaintextAccuracy = model::Accuracy(expected, mnist.test.labels),
    };
}

}

bool Verification::Passed() const {
    return plaintextAccuracy - accuracy <= MaxAccuracyLoss;
}

std::vector<Verification> Verify(const Config& config, const Mnist& mnist, const DataDir& data, const ResultDir& results) {
    const DataSizes sizes = data.ReadSizes();
    if (mnist.train.GetSize() != sizes.train || mnist.test.GetSize() != sizes.test)
        throw std::runtime_error("the dataset is not the one encrypted in " + data.GetPath().string());

    const Packing packing(sizes.features, Scheme::FromConfig(config).slots);
    const Decryptor decryptor(ReadContext(data.ContextFile()), ReadSecretKey(data.SecretKeyFile()));
    std::vector<Verification> verifications;
    if (fs::exists(results.TrainedWeightsFile()))
        verifications.push_back(VerifyTraining(mnist, packing, decryptor, results));
    if (fs::exists(results.PredictionsFile()))
        verifications.push_back(VerifyInference(mnist, packing, decryptor, results));
    if (verifications.empty())
        throw std::runtime_error("no results in " + results.GetPath().string());
    return verifications;
}

void WriteReport(const fs::path& path, const std::vector<Verification>& verifications) {
    std::ofstream out(path);
    out << "phase\tmax_error\taccuracy\tplaintext_accuracy\n";
    for (const auto& v : verifications)
        out << v.phase << '\t' << v.maxError << '\t' << v.accuracy << '\t' << v.plaintextAccuracy << '\n';
}

}
