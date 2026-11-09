#ifndef API_PLAINTEXT_HPP
#define API_PLAINTEXT_HPP

#include <any>
#include <complex>
#include <iostream>
#include <memory>
#include <vector>

#include "Definitions.hpp"

namespace fideslib {

class PlaintextImpl {
  public:
    PlaintextImpl() = default;
    ~PlaintextImpl();

    PlaintextImpl(const CryptoContext<DCRTPoly>&& context);

    PlaintextImpl(const PlaintextImpl&);
    PlaintextImpl(const Plaintext&);
    PlaintextImpl& operator=(const PlaintextImpl&) = delete;
    PlaintextImpl& operator=(const Plaintext&) = delete;

    PlaintextImpl(PlaintextImpl&&) = delete;
    PlaintextImpl(Plaintext&&) = delete;
    PlaintextImpl& operator=(PlaintextImpl&&) = delete;
    PlaintextImpl& operator=(Plaintext&&) = delete;

    void SetLength(size_t length);
    void SetSlots(uint32_t slots);

    double GetLogPrecision() const;
    uint32_t GetLevel() const;
    uint32_t GetSlots() const;
    std::vector<std::complex<double>> GetCKKSPackedValue() const;
    std::vector<double> GetRealPackedValue() const;

    friend std::ostream& operator<<(std::ostream& os, const PlaintextImpl& pt);

    std::any cpu;
    uint32_t gpu = 0;

    bool loaded = false;

    CryptoContext<DCRTPoly> parent_context;
};

std::ostream& operator<<(std::ostream& os, const Plaintext& pt);
bool operator==(const PlaintextImpl& lhs, const PlaintextImpl& rhs);
bool operator!=(const PlaintextImpl& lhs, const PlaintextImpl& rhs);
}

#endif
