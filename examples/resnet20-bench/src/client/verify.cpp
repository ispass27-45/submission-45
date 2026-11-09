#include "client/verify.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

#include "common/cifar.hpp"
#include "common/model.hpp"
#include "common/tensors.hpp"

namespace resnet20::client {

namespace {

size_t ArgMax(const double* logits) {
    return static_cast<size_t>(std::max_element(logits, logits + ClassCount) - logits);
}

double Percent(size_t part, size_t whole) {
    return 100.0 * static_cast<double>(part) / static_cast<double>(whole);
}

}

Verification Verify(const Config& config, const Workspace& workspace, const ResultDir& results) {
    const Scheme scheme = Scheme::FromConfig(config, Model::Load(workspace.ModelFile()).GetReluDegree());
    const DataDir data(workspace.EncryptedDir(scheme.GetDataName()));
    const auto indices = data.ReadImageIndices();
    const auto images = LoadCifarImages(workspace.CifarTestFile(), indices);
    const auto reference = ReadTensors(workspace.ReferenceFile());
    const Tensor& plain = reference.at("chebyshev.logits");
    const Tensor& exact = reference.at("float.logits");
    const auto logits = ReadCiphertexts(results.LogitsFile());
    if (logits.size() != images.size())
        throw std::runtime_error(results.LogitsFile().string() + " does not hold every image");

    auto context = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>>(ReadContext(data.ContextFile())->cpu);
    auto secretKey = std::any_cast<lbcrypto::PrivateKey<lbcrypto::DCRTPoly>>(ReadSecretKey(data.SecretKeyFile())->pimpl);
    Verification v{ .images = images.size(), .agreeing = 0, .undecodable = 0, .maxLogitError = 0 };
    size_t correct = 0, plainCorrect = 0, exactCorrect = 0;
    std::ofstream classes(results.ClassesFile());
    classes << "index\tlabel\tplaintext\tencrypted\n";
    for (size_t i = 0; i < images.size(); ++i) {
        const double* expected = &plain.data[indices[i] * ClassCount];
        const size_t label = static_cast<size_t>(images[i].label);
        plainCorrect += ArgMax(expected) == label;
        exactCorrect += ArgMax(&exact.data[indices[i] * ClassCount]) == label;

        lbcrypto::Plaintext pt;
        try {
            context->Decrypt(secretKey, logits[i], &pt);
        } catch (const std::exception&) {
            ++v.undecodable;
            classes << indices[i] << '\t' << label << '\t' << ArgMax(expected) << "\t-1\n";
            continue;
        }
        const auto values = pt->GetRealPackedValue();
        classes << indices[i] << '\t' << label << '\t' << ArgMax(expected) << '\t' << ArgMax(values.data()) << '\n';
        for (size_t j = 0; j < ClassCount; ++j)
            v.maxLogitError = std::max(v.maxLogitError, std::abs(values[j] - expected[j]));
        v.agreeing += ArgMax(values.data()) == ArgMax(expected);
        correct += ArgMax(values.data()) == label;
    }
    v.accuracy = Percent(correct, v.images);
    v.plaintextAccuracy = Percent(plainCorrect, v.images);
    v.floatAccuracy = Percent(exactCorrect, v.images);
    return v;
}

void WriteReport(const fs::path& path, const Verification& v) {
    std::ofstream out(path);
    out << "images\tagreeing\tundecodable\tmax_logit_error\taccuracy\tplaintext_accuracy\tfloat_accuracy\n"
        << v.images << '\t' << v.agreeing << '\t' << v.undecodable << '\t' << v.maxLogitError << '\t' << v.accuracy << '\t' << v.plaintextAccuracy << '\t'
        << v.floatAccuracy << '\n';
}

}
