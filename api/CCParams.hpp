#ifndef API_CCPARAMS_HPP
#define API_CCPARAMS_HPP

#include <any>
#include <cinttypes>
#include <sys/types.h>
#include <vector>

#include "Definitions.hpp"

namespace fideslib {

template <typename T> class CCParams;

template <> class CCParams<CryptoContextCKKSRNS> {
  public:
    CCParams();
    ~CCParams() = default;

    CCParams(const CCParams&) = delete;
    CCParams& operator=(const CCParams&) = delete;

    CCParams(CCParams&&) = delete;
    CCParams& operator=(CCParams&&) = delete;

    void SetMultiplicativeDepth(uint32_t depth);
    void SetScalingModSize(uint32_t size);
    void SetBatchSize(uint32_t size);
    void SetRingDim(uint32_t dim);
    void SetScalingTechnique(ScalingTechnique tech);
    void SetNumLargeDigits(uint32_t numDigits);
    void SetFirstModSize(uint32_t size);
    void SetDigitSize(uint32_t size);
    void SetKeySwitchTechnique(KeySwitchTechnique tech);
    void SetSecretKeyDist(SecretKeyDist dist);
    void SetSecurityLevel(SecurityLevel level);
    void SetCKKSDataType(CKKSDataType type);

    void SetDevices(std::vector<int>&& devices);
    void SetPlaintextAutoload(bool autoload);
    void SetCiphertextAutoload(bool autoload);

    SecretKeyDist GetSecretKeyDist() const;
    uint32_t GetMultiplicativeDepth() const;
    uint32_t GetBatchSize() const;
    CKKSDataType GetCKKSDataType() const;

    std::any cpu;
    std::vector<int> devices = {};
    SecretKeyDist keyDist = UNIFORM_TERNARY;
    bool plaintextAutoload = false;
    bool ciphertextAutoload = true;
};
}

#endif
