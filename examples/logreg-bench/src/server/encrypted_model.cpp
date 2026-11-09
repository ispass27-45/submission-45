#include "server/encrypted_model.hpp"

#include <stdexcept>
#include <string>

#include "common/model.hpp"

namespace logreg::server {

EncryptedModel::EncryptedModel(Session& session, const Scheme& scheme, const Packing& packing, size_t trainSamples)
: m_context(session.GetContext()), m_scheme(scheme), m_packing(packing), m_trainSamples(trainSamples), m_prescale(m_context->GetPreScaleFactor(packing.GetCols())) {
}

Ciphertext EncryptedModel::Predict(const Ciphertext& features, const Ciphertext& weights) {
    auto z = m_context->EvalMult(features, weights);
    m_context->AccumulateSumInPlace(z, static_cast<int>(m_packing.GetCols()), 1);
    Sigmoid(z);
    return z;
}

void EncryptedModel::TrainIteration(const std::vector<Ciphertext>& features, const std::vector<Ciphertext>& labels, Ciphertext& weights, size_t iteration) {
    const size_t ct = iteration % features.size();
    const bool boot = model::BootstrapsAfter(iteration);
    const int cols = static_cast<int>(m_packing.GetCols());
    const int rows = static_cast<int>(m_packing.GetRows());
    const size_t batch = m_packing.GetSamplesIn(ct, m_trainSamples);

    const double step = model::LearningRate(iteration) / static_cast<double>(batch) * (boot ? m_prescale : 1.0);

    auto error = Predict(features[ct], weights);
    m_context->EvalSubInPlace(error, labels[ct]);
    m_context->AccumulateSumInPlace(error, cols, static_cast<int>(m_packing.GetSlots() - 1));
    auto gradient = m_context->EvalMult(error, m_context->EvalMult(features[ct], step));
    m_context->AccumulateSumInPlace(gradient, rows * cols, 1, cols);

    if (boot)
        m_context->EvalMultInPlace(weights, m_prescale);
    m_context->EvalSubInPlace(weights, gradient);
    if (boot)
        Bootstrap(weights);
}

void EncryptedModel::Sigmoid(Ciphertext& z) {
    auto z3 = m_context->EvalSquare(z);
    z3 = m_context->EvalMult(z3, m_context->EvalMult(z, GetMask(model::SigmoidC3, z)));
    m_context->EvalMultInPlace(z, GetMask(model::SigmoidC1, z));
    m_context->EvalAddInPlace(z, z3);
    m_context->EvalAddInPlace(z, GetMask(model::SigmoidC0, z));
}

void EncryptedModel::Bootstrap(Ciphertext& weights) {
    weights->SetSlots(m_packing.GetCols());
    m_context->EvalBootstrapInPlace(weights, 1, 0, true);
    weights->SetSlots(m_packing.GetSlots());
    if (weights->GetLevel() != m_scheme.GetTrainDataLevel())
        throw std::runtime_error("the bootstrap leaves level " + std::to_string(weights->GetLevel()) + ", training needs " + std::to_string(m_scheme.GetTrainDataLevel()));
}

fideslib::Plaintext& EncryptedModel::GetMask(double coefficient, const Ciphertext& ct) {
    const size_t level = ct->GetLevel() + (ct->GetNoiseScaleDeg() == 2 ? 1 : 0);
    fideslib::Plaintext& pt = m_masks[{ coefficient, level }];
    if (!pt) {
        std::vector<double> values(m_packing.GetCols(), 0.0);
        values[0] = coefficient;
        pt = m_context->MakeCKKSPackedPlaintext(values, 1, level, nullptr, m_packing.GetCols());
        m_context->LoadPlaintext(pt);
    }
    return pt;
}

}
