#ifndef RESNET20_SERVER_ENCRYPTED_RESNET_HPP
#define RESNET20_SERVER_ENCRYPTED_RESNET_HPP

#include <array>
#include <map>
#include <string>
#include <vector>

#include "common/config.hpp"
#include "common/model.hpp"
#include "server/packing.hpp"
#include "server/session.hpp"

namespace resnet20::server {

class EncryptedResNet {
  public:
    EncryptedResNet(Session& session, const Model& model, const Scheme& scheme);

    Ciphertext Infer(const Ciphertext& image);

  private:

    struct Encodable {
        SlotVector values;
        size_t slots;
        std::map<size_t, fideslib::Plaintext> plaintexts;
    };

    struct EncodedConv {
        const Conv* conv;
        std::vector<std::vector<Encodable>> weights;
        std::vector<Encodable> biases;
        Encodable stemMask;
    };

    struct EncodedDownsample {
        DownsampleSpec spec;
        Encodable firstHalf;
        Encodable secondHalf;
        std::vector<Encodable> columns;
        std::vector<Encodable> rows;
        std::vector<Encodable> channels;
    };

    Ciphertext ResidualBlock(const std::string& prefix, const Ciphertext& x);
    Ciphertext DownsamplingBlock(const std::string& prefix, size_t downsample, const Ciphertext& x);

    Ciphertext Convolve(const std::string& name, const Ciphertext& x, size_t half = 0);
    Ciphertext Downsample(size_t downsample, Ciphertext first, Ciphertext second);
    Ciphertext Classify(Ciphertext x);
    void Relu(Ciphertext& x, double scale);
    void Bootstrap(Ciphertext& x);

    fideslib::Plaintext& Encode(Encodable& e, const Ciphertext& ct);

    double GetScale(const std::string& conv) const {
        return m_convs.at(conv).conv->scale;
    }

    FidesContext& m_context;
    Scheme m_scheme;
    uint32_t m_reluDegree;
    double m_prescale;
    fideslib::Plaintext m_ones;
    std::map<std::string, EncodedConv> m_convs;
    std::vector<EncodedDownsample> m_downsamples;
    std::vector<Encodable> m_fcWeights;
    Encodable m_fcBias;
    std::map<double, std::vector<double>> m_reluCoefficients;
};

}

#endif
