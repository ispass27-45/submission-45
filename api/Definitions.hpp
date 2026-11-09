#ifndef API_DEFINITIONS_HPP
#define API_DEFINITIONS_HPP

#include <cinttypes>
#include <memory>

namespace fideslib {

typedef uint32_t CryptoContextCKKSRNS;

typedef uint32_t DCRTPoly;

template <typename T> class CiphertextImpl;

template <typename T> using Ciphertext = std::shared_ptr<CiphertextImpl<T>>;

template <typename T> class CryptoContextImpl;

template <typename T> using CryptoContext = std::shared_ptr<CryptoContextImpl<T>>;

class PlaintextImpl;

using Plaintext = std::shared_ptr<PlaintextImpl>;

enum PKESchemeFeature {
    PKE = 0x01,
    KEYSWITCH = 0x02,
    PRE = 0x04,
    LEVELEDSHE = 0x08,
    ADVANCEDSHE = 0x10,
    MULTIPARTY = 0x20,
    FHE = 0x40,
    SCHEMESWITCH = 0x80,
};

struct DecryptResult {
    bool isValid;
    uint32_t messageLength;
};

enum ScalingTechnique {
    FIXEDMANUAL = 0,
    FIXEDAUTO,
    FLEXIBLEAUTO,
    FLEXIBLEAUTOEXT,
};

enum KeySwitchTechnique {
    INVALID_KS_TECH = 0,

    HYBRID = 2,
};

enum SecretKeyDist {
    GAUSSIAN = 0,
    UNIFORM_TERNARY = 1,
    SPARSE_TERNARY = 2,
    SPARSE_ENCAPSULATED = 3,
};

enum CKKSDataType {
    REAL = 0,
    COMPLEX = 1,
};

enum SecurityLevel {
    HEStd_128_classic,
    HEStd_192_classic,
    HEStd_256_classic,
    HEStd_128_quantum,
    HEStd_192_quantum,
    HEStd_256_quantum,
    HEStd_NotSet,
};

enum class BootstrapMode {
    UNCONFIGURED = 0,
    STANDARD,
    STC_FIRST,
    FBT,
    FEFBT,
};

inline const char* BootstrapModeName(BootstrapMode mode) {
    switch (mode) {
    case BootstrapMode::STANDARD: return "the standard bootstrap (EvalBootstrapSetup)";
    case BootstrapMode::STC_FIRST: return "the SlotsToCoeffs-first bootstrap (EvalBootstrapStCFirst)";
    case BootstrapMode::FBT: return "a reserved bootstrap mode";
    case BootstrapMode::FEFBT: return "a reserved bootstrap mode";
    case BootstrapMode::UNCONFIGURED:
    default: return "no bootstrapping setup";
    }
}

}

#endif
