#include "server/encrypted_resnet.hpp"

#include <functional>
#include <stdexcept>

namespace resnet20::server {

namespace {

constexpr size_t ClassifierSlots = 64 * 64;

}

EncryptedResNet::EncryptedResNet(Session& session, const Model& model, const Scheme& scheme)
: m_context(session.GetContext()), m_scheme(scheme), m_reluDegree(model.GetReluDegree()), m_prescale(m_context->GetPreScaleFactor(Parameters::Slots)) {
    auto encodable = [](SlotVector values, size_t slots) { return Encodable{ std::move(values), slots, {} }; };

    for (const auto& spec : GetConvSpecs()) {
        const Conv& conv = model.GetConv(spec.name);
        const PackedConv packed = PackConv(conv, conv.scale * m_prescale);
        EncodedConv encoded{ .conv = &conv, .stemMask = encodable(packed.stemMask, packed.slots) };
        for (const auto& half : packed.weights) {
            encoded.weights.emplace_back();
            for (const auto& v : half)
                encoded.weights.back().push_back(encodable(v, packed.slots));
        }
        for (const auto& v : packed.biases)
            encoded.biases.push_back(encodable(v, packed.slots));
        m_convs.emplace(spec.name, std::move(encoded));
    }

    for (const auto& spec : GetDownsampleSpecs()) {
        const PackedDownsample packed = PackDownsample(spec, m_prescale);
        EncodedDownsample encoded{ .spec = spec, .firstHalf = encodable(packed.firstHalf, packed.slots), .secondHalf = encodable(packed.secondHalf, packed.slots) };
        for (const auto& v : packed.columns)
            encoded.columns.push_back(encodable(v, packed.slots));
        for (const auto& v : packed.rows)
            encoded.rows.push_back(encodable(v, packed.slots));
        for (const auto& v : packed.channels)
            encoded.channels.push_back(encodable(v, packed.slots));
        m_downsamples.push_back(std::move(encoded));
    }

    const PackedClassifier classifier = PackClassifier(model);
    for (const auto& v : classifier.weights)
        m_fcWeights.push_back(encodable(v, ClassifierSlots));
    m_fcBias = encodable(classifier.bias, ClassifierSlots);
}

Ciphertext EncryptedResNet::Infer(const Ciphertext& image) {
    auto x = Convolve("conv1", image);
    Bootstrap(x);
    Relu(x, GetScale("conv1"));
    for (size_t stage = 1; stage <= 3; ++stage) {
        for (size_t block = 0; block < 3; ++block) {
            const std::string prefix = "layer" + std::to_string(stage) + "." + std::to_string(block);
            x = stage > 1 && block == 0 ? DownsamplingBlock(prefix, stage - 2, x) : ResidualBlock(prefix, x);
        }
    }
    return Classify(x);
}

Ciphertext EncryptedResNet::ResidualBlock(const std::string& prefix, const Ciphertext& x) {
    auto h = Convolve(prefix + ".conv1", x);
    Bootstrap(h);
    Relu(h, GetScale(prefix + ".conv1"));

    auto y = Convolve(prefix + ".conv2", h);
    const double s2 = GetScale(prefix + ".conv2");
    m_context->EvalAddInPlace(y, m_context->EvalMult(x, s2 * m_prescale));
    Bootstrap(y);
    Relu(y, s2);
    return y;
}

Ciphertext EncryptedResNet::DownsamplingBlock(const std::string& prefix, size_t downsample, const Ciphertext& x) {
    const std::string conv1 = prefix + ".conv1", shortcut = prefix + ".downsample";
    auto h = Downsample(downsample, Convolve(conv1, x, 0), Convolve(conv1, x, 1));
    Bootstrap(h);
    Relu(h, GetScale(conv1));

    auto y = Convolve(prefix + ".conv2", h);
    m_context->EvalAddInPlace(y, Downsample(downsample, Convolve(shortcut, x, 0), Convolve(shortcut, x, 1)));
    Bootstrap(y);
    Relu(y, GetScale(prefix + ".conv2"));
    return y;
}

Ciphertext EncryptedResNet::Convolve(const std::string& name, const Ciphertext& x, size_t half) {
    EncodedConv& conv = m_convs.at(name);
    const ConvSpec& spec = conv.conv->spec;
    const auto taps = GetTapRotations(spec);
    const int stride = GetDiagonalStride(spec);
    const int diagonals = GetDiagonalCount(spec);
    const int tapCount = static_cast<int>(taps.size());

    std::vector<fideslib::Plaintext> weights;
    for (auto& w : conv.weights.at(half))
        weights.push_back(Encode(w, x));

    auto y = x->Clone();
    if (spec.kind == ConvKind::Stem)
        m_context->SpecialConvolutionTransformInPlace(y, diagonals, tapCount, weights, Encode(conv.stemMask, x), taps, stride, stride);
    else
        m_context->ConvolutionTransformInPlace(y, diagonals, tapCount, weights, taps, stride);
    m_context->EvalAddInPlace(y, Encode(conv.biases.at(half), y));
    return y;
}

Ciphertext EncryptedResNet::Downsample(size_t downsample, Ciphertext first, Ciphertext second) {
    EncodedDownsample& d = m_downsamples.at(downsample);
    Bootstrap(first);
    Bootstrap(second);

    m_context->EvalMultInPlace(first, Encode(d.firstHalf, first));
    m_context->EvalMultInPlace(second, Encode(d.secondHalf, second));
    m_context->EvalAddInPlace(first, second);
    auto x = first;

    size_t mask = 0;
    for (int step : d.spec.GetColumnSteps()) {
        if (step > 1)
            m_context->EvalMultInPlace(x, Encode(d.columns.at(mask++), x));
        auto rotated = x->Clone();
        m_context->EvalRotateInPlace(rotated, step);
        m_context->EvalAddInPlace(x, rotated);
    }

    Ciphertext rows;
    for (size_t i = 0; i < d.rows.size(); ++i) {
        auto masked = m_context->EvalMult(x, Encode(d.rows[i], x));
        rows = rows ? m_context->EvalAdd(rows, masked) : masked;
        if (i + 1 < d.rows.size())
            m_context->EvalRotateInPlace(x, d.spec.GetRowStep());
    }

    Ciphertext channels;
    for (auto& mask : d.channels) {
        auto masked = m_context->EvalMult(rows, Encode(mask, rows));
        channels = channels ? m_context->EvalAdd(channels, masked) : masked;
        m_context->EvalRotateInPlace(channels, d.spec.GetChannelStep());
    }

    const auto rotations = d.spec.GetFinalRotations();
    m_context->EvalRotateInPlace(channels, rotations[0]);
    for (size_t i = 1; i < rotations.size(); ++i) {
        auto copy = channels->Clone();
        m_context->EvalRotateInPlace(copy, rotations[i]);
        m_context->EvalAddInPlace(channels, copy);
    }
    channels->SetSlots(Parameters::Slots);
    return channels;
}

Ciphertext EncryptedResNet::Classify(Ciphertext x) {
    m_context->AccumulateSumInPlace(x, 64, 1);
    Ciphertext logits;
    for (size_t j = 0; j < ClassCount; ++j) {
        auto rotated = x->Clone();
        if (j > 0)
            m_context->EvalRotateInPlace(rotated, -static_cast<int>(j));
        m_context->EvalMultInPlace(rotated, Encode(m_fcWeights[j], rotated));
        logits = logits ? m_context->EvalAdd(logits, rotated) : rotated;
    }
    m_context->AccumulateSumInPlace(logits, 64, 64);
    m_context->EvalAddInPlace(logits, Encode(m_fcBias, logits));
    return logits;
}

void EncryptedResNet::Relu(Ciphertext& x, double scale) {
    auto& coefficients = m_reluCoefficients[scale];
    if (coefficients.empty()) {
        std::function<double(double)> relu = [scale](double v) { return v > 0 ? v / scale : 0.0; };
        coefficients = m_context->GetChebyshevCoefficients(relu, -1.0, 1.0, m_reluDegree);
    }
    m_context->EvalChebyshevSeriesInPlace(x, coefficients, -1.0, 1.0);
}

void EncryptedResNet::Bootstrap(Ciphertext& x) {
    const size_t last = m_scheme.depth - (x->GetNoiseScaleDeg() == 2 ? 1 : 0);
    if (x->GetLevel() < last) {
        if (!m_ones) {
            m_ones = m_context->MakeCKKSPackedPlaintext(SlotVector(Parameters::Slots, 1.0), 1, m_scheme.depth - 1, nullptr, Parameters::Slots);
            m_context->LoadPlaintext(m_ones);
        }
        m_context->EvalMultInPlace(x, m_ones);
    }
    m_context->EvalBootstrapInPlace(x, 1, 0, true);
    if (x->GetLevel() != m_scheme.bootstrapLevels)
        throw std::runtime_error("the bootstrap leaves level " + std::to_string(x->GetLevel()) + ", the network expects " + std::to_string(m_scheme.bootstrapLevels));
}

fideslib::Plaintext& EncryptedResNet::Encode(Encodable& e, const Ciphertext& ct) {
    const size_t level = ct->GetLevel() + (ct->GetNoiseScaleDeg() == 2 ? 1 : 0);
    fideslib::Plaintext& pt = e.plaintexts[level];
    if (!pt) {
        pt = m_context->MakeCKKSPackedPlaintext(e.values, 1, static_cast<uint32_t>(level), nullptr, static_cast<uint32_t>(e.slots));
        m_context->LoadPlaintext(pt);
    }
    return pt;
}

}
