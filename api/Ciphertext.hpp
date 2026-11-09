#ifndef API_CIPHERTEXT_HPP
#define API_CIPHERTEXT_HPP

#include <any>
#include <memory>
#include <vector>

#include "constants-defs.h"
#include "lattice/hal/lat-backend.h"

#include "CryptoContext.hpp"
#include "Definitions.hpp"

namespace fideslib {

template <> class CiphertextImpl<DCRTPoly> {
  public:
    CiphertextImpl() = delete;
    ~CiphertextImpl();

    CiphertextImpl(const CryptoContext<DCRTPoly>&& context);

    CiphertextImpl(const CiphertextImpl<DCRTPoly>&);
    CiphertextImpl(const Ciphertext<DCRTPoly>&);
    CiphertextImpl& operator=(const CiphertextImpl<DCRTPoly>&) = delete;
    CiphertextImpl& operator=(const Ciphertext<DCRTPoly>&) = delete;

    CiphertextImpl(CiphertextImpl<DCRTPoly>&&) = delete;
    CiphertextImpl(Ciphertext<DCRTPoly>&&) = delete;
    CiphertextImpl& operator=(CiphertextImpl<DCRTPoly>&&) = delete;
    CiphertextImpl& operator=(Ciphertext<DCRTPoly>&&) = delete;

    Ciphertext<DCRTPoly> Clone() const;

    size_t GetLevel() const;
    size_t GetNoiseScaleDeg() const;
    double GetScalingFactor() const;
    size_t GetSlots() const;
    lbcrypto::PlaintextEncodings GetEncodingType() const;
    const std::vector<lbcrypto::DCRTPoly>& GetElements();

    void SetSlots(size_t slots);
    void SetLevel(size_t level);
    void EnsureLazyCPUCopy();
    void EnsureUpToDateCPUCopy();

    bool need_lazy_copy = false;
    std::any cpu;
    uint32_t gpu = 0;

    bool loaded = false;

    CryptoContext<DCRTPoly> parent_context;

    size_t original_level = 0;
};

Ciphertext<DCRTPoly> operator+(const Ciphertext<DCRTPoly>& lhs, const Ciphertext<DCRTPoly>& rhs);
bool operator==(const CiphertextImpl<DCRTPoly>& lhs, const CiphertextImpl<DCRTPoly>& rhs);
bool operator!=(const CiphertextImpl<DCRTPoly>& lhs, const CiphertextImpl<DCRTPoly>& rhs);
}

#endif
