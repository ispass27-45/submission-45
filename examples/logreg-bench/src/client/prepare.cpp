#include "client/prepare.hpp"

#include <algorithm>
#include <fstream>
#include <stdexcept>

#include "common/model.hpp"
#include "common/packing.hpp"

namespace logreg::client {

namespace {

void AddAccumulateRotations(std::vector<int32_t>& rotations, size_t size, size_t stride, size_t start, size_t slots) {
    for (size_t s = start; s < size; s *= 4)
        for (size_t k = 1; k < 4 && s * k < size; ++k)
            rotations.push_back(static_cast<int32_t>(stride * s * k % slots));
}

std::vector<int32_t> GetRotations(const Packing& packing) {
    const size_t cols = packing.GetCols();
    const size_t slots = packing.GetSlots();
    std::vector<int32_t> rotations;
    AddAccumulateRotations(rotations, cols, 1, 1, slots);
    AddAccumulateRotations(rotations, cols, slots - 1, 1, slots);
    AddAccumulateRotations(rotations, packing.GetRows() * cols, 1, cols, slots);
    std::sort(rotations.begin(), rotations.end());
    rotations.erase(std::unique(rotations.begin(), rotations.end()), rotations.end());
    return rotations;
}

FidesContext MakeContext(const Scheme& scheme) {
    fideslib::CCParams<fideslib::CryptoContextCKKSRNS> params;
    params.SetRingDim(scheme.ringDim);
    params.SetBatchSize(scheme.slots);
    params.SetMultiplicativeDepth(scheme.depth);
    params.SetScalingModSize(Parameters::ScaleModSize);
    params.SetFirstModSize(Parameters::FirstModSize);
    params.SetNumLargeDigits(scheme.numLargeDigits);
    params.SetSecretKeyDist(scheme.secretKeyDist);
    params.SetSecurityLevel(fideslib::HEStd_NotSet);
    params.SetScalingTechnique(fideslib::FLEXIBLEAUTO);
    params.SetKeySwitchTechnique(fideslib::HYBRID);

    params.SetDevices({ 0 });
    params.SetCiphertextAutoload(false);

    auto context = fideslib::GenCryptoContext(params);
    for (auto feature : { fideslib::PKE, fideslib::KEYSWITCH, fideslib::LEVELEDSHE, fideslib::ADVANCEDSHE, fideslib::FHE })
        context->Enable(feature);
    return context;
}

void WriteKeys(const FidesContext& context, const fideslib::KeyPair<fideslib::DCRTPoly>& keys, const DataDir& out) {
    WriteContext(out.ContextFile(), context);
    WritePublicKey(out.PublicKeyFile(), keys.publicKey);
    WriteSecretKey(out.SecretKeyFile(), keys.secretKey);

    std::ofstream mult(out.MultKeyFile(), std::ios::binary);
    if (!context->SerializeEvalMultKey(mult, fideslib::SerType::BINARY))
        throw std::runtime_error("cannot write " + out.MultKeyFile().string());
    std::ofstream rotations(out.RotationKeysFile(), std::ios::binary);
    if (!context->SerializeEvalAutomorphismKey(rotations, fideslib::SerType::BINARY))
        throw std::runtime_error("cannot write " + out.RotationKeysFile().string());
}

class Encryptor {
  public:
    Encryptor(FidesContext context, FidesPublicKey key) : m_context(std::move(context)), m_key(std::move(key)) {
    }

    std::vector<OpenFHECiphertext> Encrypt(const std::vector<std::vector<double>>& vectors, uint32_t scaleDegree, uint32_t level) const {
        std::vector<OpenFHECiphertext> ciphertexts;
        for (const auto& v : vectors) {
            auto pt = m_context->MakeCKKSPackedPlaintext(v, scaleDegree, level);
            ciphertexts.push_back(std::any_cast<OpenFHECiphertext>(m_context->Encrypt(m_key, pt)->cpu));
        }
        return ciphertexts;
    }

  private:
    FidesContext m_context;
    FidesPublicKey m_key;
};

}

void Prepare(const Config& config, const Mnist& mnist, const DataDir& out) {
    const Scheme scheme = Scheme::FromConfig(config);
    const Packing packing(mnist.train.GetFeatureCount(), scheme.slots);
    fs::create_directories(out.GetPath());

    auto context = MakeContext(scheme);
    auto keys = context->KeyGen();
    context->EvalMultKeyGen(keys.secretKey);
    context->EvalRotateKeyGen(keys.secretKey, GetRotations(packing));
    context->EvalBootstrapSetup(Parameters::LevelBudget, Parameters::BsgsDims, packing.GetCols(), 0);
    context->EvalBootstrapKeyGen(keys.secretKey, packing.GetCols());
    WriteKeys(context, keys, out);

    const Encryptor encryptor(context, keys.publicKey);
    const auto inferenceWeights = model::Train(mnist.train, packing, model::ReferenceIterations);
    const auto initialWeights = std::vector<double>(packing.GetCols(), 0.0);
    WriteCiphertexts(out.TrainFeaturesFile(), encryptor.Encrypt(packing.PackFeatures(mnist.train), 2, scheme.GetTrainDataLevel()));
    WriteCiphertexts(out.TrainLabelsFile(), encryptor.Encrypt(packing.PackLabels(mnist.train), 2, scheme.GetTrainLabelLevel()));
    WriteCiphertexts(out.InitialWeightsFile(), encryptor.Encrypt({ initialWeights }, 2, scheme.GetTrainDataLevel()));
    WriteCiphertexts(out.TestFeaturesFile(), encryptor.Encrypt(packing.PackFeatures(mnist.test), 1, scheme.GetInferLevel()));
    WriteCiphertexts(out.TestWeightsFile(), encryptor.Encrypt({ packing.PackWeights(inferenceWeights) }, 1, scheme.GetInferLevel()));
    out.WriteSizes({ packing.GetFeatures(), mnist.train.GetSize(), mnist.test.GetSize() });
}

}
