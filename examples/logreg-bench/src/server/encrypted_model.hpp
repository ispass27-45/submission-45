#ifndef LOGREG_SERVER_ENCRYPTED_MODEL_HPP
#define LOGREG_SERVER_ENCRYPTED_MODEL_HPP

#include <map>
#include <utility>
#include <vector>

#include "common/config.hpp"
#include "common/packing.hpp"
#include "server/session.hpp"

namespace logreg::server {

class EncryptedModel {
  public:
    EncryptedModel(Session& session, const Scheme& scheme, const Packing& packing, size_t trainSamples);

    Ciphertext Predict(const Ciphertext& features, const Ciphertext& weights);

    void TrainIteration(const std::vector<Ciphertext>& features, const std::vector<Ciphertext>& labels, Ciphertext& weights, size_t iteration);

  private:
    void Sigmoid(Ciphertext& z);
    void Bootstrap(Ciphertext& weights);
    fideslib::Plaintext& GetMask(double coefficient, const Ciphertext& ct);

    FidesContext& m_context;
    Scheme m_scheme;
    Packing m_packing;
    size_t m_trainSamples;
    double m_prescale;
    std::map<std::pair<double, size_t>, fideslib::Plaintext> m_masks;
};

}

#endif
