#ifndef __RAW_CIPHER_TEXT__
#define __RAW_CIPHER_TEXT__

#include "CKKS/forwardDefs.cuh"
#include "Definitions.hpp"
#include <cinttypes>
#include <vector>

#include <openfhe.h>

namespace FIDESlib::CKKS {
constexpr bool REVERSE = false;

struct RawCipherText {

    lbcrypto::Ciphertext<lbcrypto::DCRTPoly> originalCipherText;
    std::vector<std::vector<uint64_t>> sub_0;

    std::vector<std::vector<uint64_t>> sub_1;
    uint64_t* sub_2;
    std::vector<uint64_t> moduli;
    int numRes;
    int N;
    Format format;
    double Noise;
    int NoiseLevel;
    int slots;
    std::string keyid;

};

struct RawPlainText {

    lbcrypto::Plaintext originalPlainText;
    std::vector<std::vector<uint64_t>> sub_0;
    std::vector<uint64_t> moduli;
    int numRes;
    int N;
    Format format;
    double Noise;
    int slots;
    int NoiseLevel;
};

struct RawParams {
    int N;
    int L;
    int K;
    int logN;
    lbcrypto::ScalingTechnique scalingTechnique;
    std::vector<uint64_t> moduli;
    std::vector<uint64_t> root_of_unity;
    std::vector<uint64_t> cyclotomic_order;
    std::vector<uint64_t> SPECIALmoduli;
    std::vector<uint64_t> SPECIALroot_of_unity;
    std::vector<uint64_t> SPECIALcyclotomic_order;
    std::map<int, std::vector<uint64_t>> psi;
    std::map<int, std::vector<uint64_t>> psi_inv;
    std::vector<uint64_t> N_inv;
    std::vector<double> ModReduceFactor;

    int dnum;
    std::vector<std::vector<uint64_t>> PARTITIONmoduli;
    std::vector<std::vector<std::vector<uint64_t>>> PartQlHatInvModq;
    std::vector<std::vector<std::vector<std::vector<uint64_t>>>> PartQlHatModp;
    std::vector<uint64_t> PHatInvModp;
    std::vector<std::vector<uint64_t>> PHatModq;
    std::vector<uint64_t> PInvModq;

    std::vector<std::vector<uint64_t>> SparseAlphaPModq;

    std::vector<double> SparseKSpInv;

    std::vector<std::vector<uint64_t>> SparseAlphaQlModp;
    std::vector<double> SparseQlInv;

    std::vector<double> ScalingFactorReal;
    std::vector<double> ScalingFactorRealBig;

    std::vector<double> coefficientsCheby;
    int doubleAngleIts{ 0 };
    double bootK;
    uint32_t correctionFactor;
    bool sparse_encaps{ false };
    int p;
};

struct RawKeySwitchKey {
    std::vector<std::vector<std::vector<uint64_t>>> r_key_moduli;
    std::vector<std::vector<std::vector<std::vector<uint64_t>>>> r_key;
    std::vector<std::vector<std::vector<uint64_t>>> dcrt_keys;
    std::string keyid;
};

std::vector<std::vector<uint64_t>> GetRawArray(std::vector<lbcrypto::PolyImpl<lbcrypto::NativeVector>> polys);

RawCipherText GetRawCipherText(lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc, lbcrypto::Ciphertext<lbcrypto::DCRTPoly> ct, int REV = 1);

void GetOpenFHECipherText(lbcrypto::Ciphertext<lbcrypto::DCRTPoly> result, RawCipherText raw, int REV = 1);

RawPlainText GetRawPlainText(lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc, lbcrypto::Plaintext pt);
RawPlainText GetRawPlainText(lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc, lbcrypto::ReadOnlyPlaintext pt);

void GetOpenFHEPlaintext(lbcrypto::Plaintext result, RawPlainText raw, int REV = 1);

RawParams GetRawParams(lbcrypto::CryptoContext<lbcrypto::DCRTPoly> cc, FIDESlib::BOOT_CONFIG boot_conf = UNIFORM,
                       bool sparseKS = false);

struct BootPrecomputeFingerprint {
    int level = 0;
    int towers = 0;
    double scalingFactor = 0;
    uint64_t fp = 0;
};

std::vector<BootPrecomputeFingerprint> FingerprintBootPrecomputeCPU(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc,
                                                                   int slots);

std::vector<BootPrecomputeFingerprint> FingerprintBootPrecomputeGPU(FIDESlib::CKKS::Context& GPUcc, int slots);

RawKeySwitchKey GetKeySwitchKey(std::shared_ptr<lbcrypto::EvalKeyRelinImpl<lbcrypto::DCRTPoly>> ksk);

RawKeySwitchKey GetEvalKeySwitchKey(const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys);

RawKeySwitchKey GetEvalKeySwitchKey(const lbcrypto::PublicKey<lbcrypto::DCRTPoly>& publicKey);

RawKeySwitchKey GetRotationKeySwitchKey(const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys, int index, lbcrypto::CryptoContext<lbcrypto::DCRTPoly> cc);

RawKeySwitchKey GetRotationKeySwitchKey(const lbcrypto::PublicKey<lbcrypto::DCRTPoly>& publicKey, int index);

RawKeySwitchKey GetConjugateKeySwitchKey(const lbcrypto::PublicKey<lbcrypto::DCRTPoly>& publicKey);

void GenAndAddRotationKeys(lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc, const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys, FIDESlib::CKKS::Context& GPUcc, std::vector<int> indexes);

std::shared_ptr<std::map<uint32_t, lbcrypto::EvalKey<lbcrypto::DCRTPoly>>> GenRotationKeys(const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys, std::vector<int> indexes);

std::shared_ptr<std::map<uint32_t, lbcrypto::EvalKey<lbcrypto::DCRTPoly>>> GenRotationKeys(const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>& keys, std::vector<int> indexes);

void AddRotationKeys(const lbcrypto::PublicKey<lbcrypto::DCRTPoly>& publicKey, FIDESlib::CKKS::Context& GPUcc, std::vector<int> indexes);

void AddBootstrapPlaintexts(lbcrypto::CryptoContext<lbcrypto::DCRTPoly> cc, int slots, FIDESlib::CKKS::Context& GPUcc_, FIDESlib::CKKS::BootstrapPrecomputation& result);

std::vector<int> GetBootstrapIndexes(lbcrypto::CryptoContext<lbcrypto::DCRTPoly> cc, int slots, FIDESlib::CKKS::BootstrapPrecomputation* result_);

void AddBootstrapPrecomputation(const lbcrypto::PublicKey<lbcrypto::DCRTPoly>& publicKey, int slots, FIDESlib::CKKS::Context& GPUcc_);

void AddBootstrapPrecomputation(lbcrypto::CryptoContext<lbcrypto::DCRTPoly> cc, const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys,
                                int slots, FIDESlib::CKKS::Context& GPUcc);

void AddBootstrapKeys(const lbcrypto::PublicKey<lbcrypto::DCRTPoly>& publicKey, int slots, FIDESlib::CKKS::Context& GPUcc_);

void GenBootstrapKeys(const lbcrypto::KeyPair<lbcrypto::DCRTPoly>& keys, int slots, bool SSE);
void GenBootstrapKeys(const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>& keys, int slots, bool SSE = false);
}

#endif
