#include "client/prepare.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

#include "common/cifar.hpp"
#include "common/model.hpp"

namespace resnet20::client {

namespace {

void AddAccumulateRotations(std::set<int>& rotations, int size, int stride) {
    for (int s = 1; s < size; s *= 4)
        for (int k = 1; k < 4 && s * k < size; ++k)
            rotations.insert(stride * s * k);
}

std::vector<int32_t> GetRotations(const FidesContext& context) {
    std::set<int> rotations;
    for (const auto& spec : GetConvSpecs()) {
        const auto taps = GetTapRotations(spec);
        rotations.insert(taps.begin(), taps.end());
        const int stride = GetDiagonalStride(spec);
        for (int r : context->GetConvolutionTransformRotationIndices(0, static_cast<int>(taps.size()), stride, GetDiagonalCount(spec)))
            rotations.insert(r);
        if (spec.kind == ConvKind::Stem)
            rotations.insert(stride);
    }
    for (const auto& spec : GetDownsampleSpecs()) {
        const auto columns = spec.GetColumnSteps();
        const auto finals = spec.GetFinalRotations();
        rotations.insert(columns.begin(), columns.end());
        rotations.insert(finals.begin(), finals.end());
        rotations.insert({ spec.GetRowStep(), spec.GetChannelStep() });
    }
    AddAccumulateRotations(rotations, 64, 1);
    AddAccumulateRotations(rotations, 64, 64);
    for (int j = 1; j < static_cast<int>(ClassCount); ++j)
        rotations.insert(-j);
    rotations.erase(0);
    return { rotations.begin(), rotations.end() };
}

FidesContext MakeContext(const Scheme& scheme) {
    fideslib::CCParams<fideslib::CryptoContextCKKSRNS> params;
    params.SetRingDim(scheme.ringDim);
    params.SetBatchSize(Parameters::Slots);
    params.SetMultiplicativeDepth(scheme.depth);
    params.SetScalingModSize(Parameters::ScaleModSize);
    params.SetFirstModSize(Parameters::FirstModSize);
    params.SetNumLargeDigits(Parameters::NumLargeDigits);
    params.SetSecretKeyDist(fideslib::SPARSE_ENCAPSULATED);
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

std::vector<size_t> PickImages(const fs::path& batch, size_t count) {
    std::vector<size_t> all(CountCifarImages(batch));
    if (count > all.size())
        throw std::runtime_error(batch.string() + " does not hold " + std::to_string(count) + " images");
    std::iota(all.begin(), all.end(), 0);
    std::vector<size_t> picked;
    std::sample(all.begin(), all.end(), std::back_inserter(picked), count, std::mt19937(42));
    return picked;
}

}

void Prepare(const Config& config, const Workspace& workspace, size_t images) {
    const Model model = Model::Load(workspace.ModelFile());
    const Scheme scheme = Scheme::FromConfig(config, model.GetReluDegree());
    const DataDir out(workspace.EncryptedDir(scheme.GetDataName()));
    fs::create_directories(out.GetPath());

    auto context = MakeContext(scheme);
    auto keys = context->KeyGen();
    context->EvalMultKeyGen(keys.secretKey);
    context->EvalRotateKeyGen(keys.secretKey, GetRotations(context));
    context->EvalBootstrapSetup(Parameters::LevelBudget, Parameters::BsgsDims, Parameters::Slots, 0);
    context->EvalBootstrapKeyGen(keys.secretKey, Parameters::Slots);
    WriteKeys(context, keys, out);

    const auto indices = PickImages(workspace.CifarTestFile(), images);
    std::vector<OpenFHECiphertext> encrypted;
    for (const auto& image : LoadCifarImages(workspace.CifarTestFile(), indices)) {
        auto pt = context->MakeCKKSPackedPlaintext(ToSlots(image, model), 1, scheme.GetInputLevel(), nullptr, Parameters::Slots);
        encrypted.push_back(std::any_cast<OpenFHECiphertext>(context->Encrypt(keys.publicKey, pt)->cpu));
    }
    WriteCiphertexts(out.ImagesFile(), encrypted);
    out.WriteImageIndices(indices);
}

}
