#ifndef API_CRYPTOCONTEXT_HPP
#define API_CRYPTOCONTEXT_HPP

#include <any>
#include <complex>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include "CCParams.hpp"
#include "Ciphertext.hpp"
#include "Definitions.hpp"
#include "KeyPair.hpp"
#include "Plaintext.hpp"
#include "PublicKey.hpp"
#include "Serialize.hpp"

namespace fideslib {

template <> class CryptoContextImpl<DCRTPoly> {
  public:
    CryptoContextImpl() = default;
    ~CryptoContextImpl();

    CryptoContextImpl(const CryptoContextImpl&) = delete;
    CryptoContextImpl& operator=(const CryptoContextImpl&) = delete;

    CryptoContextImpl(CryptoContextImpl&&) = default;
    CryptoContextImpl& operator=(CryptoContextImpl&&) = delete;

    void Enable(PKESchemeFeature feature);
    void Enable(uint32_t featureMask);

    uint32_t GetCyclotomicOrder() const;
    uint32_t GetRingDimension() const;
    double GetPreScaleFactor(uint32_t slots);

    void SetAutoLoadPlaintexts(bool autoload);
    void SetAutoLoadCiphertexts(bool autoload);
    void SetDevices(const std::vector<int>& devices);

    void LoadContext(const PublicKey<DCRTPoly>& publicKey);

    void LoadPlaintext(Plaintext& pt);

    void LoadCiphertext(Ciphertext<DCRTPoly>& ct);

    void UnloadCiphertext(Ciphertext<DCRTPoly>& ct);

    KeyPair<DCRTPoly> KeyGen();

    void EvalMultKeyGen(const PrivateKey<DCRTPoly>& sk);

    void EvalRotateKeyGen(const PrivateKey<DCRTPoly>& sk, const std::vector<int32_t>& steps);

    void EvalBootstrapSetup(const std::vector<uint32_t>& levelBudget = { 5, 4 },
        std::vector<uint32_t> dim1 = { 0, 0 },
        uint32_t slots = 0,
        uint32_t correctionFactor = 0,
        bool precompute = true,
        bool btsfirstboot = false);

    void EvalBootstrapKeyGen(const PrivateKey<DCRTPoly>& secretKey, uint32_t slots);

    static bool SerializeEvalMultKey(std::ostream& ser, const SerType& sertype, const std::string& keyTag = "");
    static bool SerializeEvalAutomorphismKey(std::ostream& ser, const SerType& sertype, const std::string& keyTag = "");

    bool DeserializeEvalMultKey(std::istream& ser, const SerType& sertype) const;
    bool DeserializeEvalAutomorphismKey(std::istream& ser, const SerType& sertype) const;

    Plaintext
    MakeCKKSPackedPlaintext(const std::vector<std::complex<double>>& value, size_t noiseScaleDeg = 1, uint32_t level = 0, std::shared_ptr<void> params = nullptr, uint32_t slots = 0);
    Plaintext
    MakeCKKSPackedPlaintext(const std::vector<double>& value, size_t noiseScaleDeg = 1, uint32_t level = 0, std::shared_ptr<void> params = nullptr, uint32_t slots = 0);

    Ciphertext<DCRTPoly> Encrypt(Plaintext& pt, const PublicKey<DCRTPoly>& pk);
    Ciphertext<DCRTPoly> Encrypt(const PublicKey<DCRTPoly>& pk, Plaintext& pt);
    Ciphertext<DCRTPoly> Encrypt(Plaintext& pt, const PrivateKey<DCRTPoly>& sk);
    Ciphertext<DCRTPoly> Encrypt(const PrivateKey<DCRTPoly>& sk, Plaintext& pt);
    DecryptResult Decrypt(Ciphertext<DCRTPoly>& ct, const PrivateKey<DCRTPoly>& sk, Plaintext* pt);
    DecryptResult Decrypt(const PrivateKey<DCRTPoly>& sk, Ciphertext<DCRTPoly>& ct, Plaintext* pt);

    Ciphertext<DCRTPoly> EvalNegate(const Ciphertext<DCRTPoly>& ct);
    void EvalNegateInPlace(Ciphertext<DCRTPoly>& ct);

    Ciphertext<DCRTPoly> EvalAdd(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalAdd(const Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalAdd(Plaintext& pt, const Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalAdd(const Ciphertext<DCRTPoly>& ct, double scalar);
    Ciphertext<DCRTPoly> EvalAdd(double scalar, const Ciphertext<DCRTPoly>& ct);
    void EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    void EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    void EvalAddInPlace(Plaintext& pt, Ciphertext<DCRTPoly>& ct1);
    void EvalAddInPlace(Ciphertext<DCRTPoly>& ct1, double scalar);
    void EvalAddInPlace(double scalar, Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalAddMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalAddMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalAddMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct);
    void EvalAddMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);

    Ciphertext<DCRTPoly> EvalAddMany(const std::vector<Ciphertext<DCRTPoly>>& ciphertexts);
    void EvalAddManyInPlace(std::vector<Ciphertext<DCRTPoly>>& ciphertexts);

    Ciphertext<DCRTPoly> EvalSub(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalSub(const Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalSub(Plaintext& pt, const Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalSub(const Ciphertext<DCRTPoly>& ct, double scalar);
    Ciphertext<DCRTPoly> EvalSub(double scalar, const Ciphertext<DCRTPoly>& ct);
    void EvalSubInPlace(Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    void EvalSubInPlace(Ciphertext<DCRTPoly>& ct1, double scalar);
    void EvalSubInPlace(double scalar, Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalSubMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalSubMutable(Ciphertext<DCRTPoly>& ct, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalSubMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct);
    void EvalSubMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);

    Ciphertext<DCRTPoly> EvalMult(const Ciphertext<DCRTPoly>& ct1, const Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalMult(const Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalMult(Plaintext& pt, const Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalMult(const Ciphertext<DCRTPoly>& ct1, double scalar);
    Ciphertext<DCRTPoly> EvalMult(double scalar, const Ciphertext<DCRTPoly>& ct1);
    void EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    void EvalMultInPlace(Ciphertext<DCRTPoly>& ct1, double scalar);
    void EvalMultInPlace(double scalar, Ciphertext<DCRTPoly>& ct1);
    Ciphertext<DCRTPoly> EvalMultMutable(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);
    Ciphertext<DCRTPoly> EvalMultMutable(Ciphertext<DCRTPoly>& ct1, Plaintext& pt);
    Ciphertext<DCRTPoly> EvalMultMutable(Plaintext& pt, Ciphertext<DCRTPoly>& ct1);
    void EvalMultMutableInPlace(Ciphertext<DCRTPoly>& ct1, Ciphertext<DCRTPoly>& ct2);

    Ciphertext<DCRTPoly> EvalSquare(const Ciphertext<DCRTPoly>& ct);
    void EvalSquareInPlace(Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalSquareMutable(Ciphertext<DCRTPoly>& ct);

    Ciphertext<DCRTPoly> EvalRotate(const Ciphertext<DCRTPoly>& ciphertext, int32_t index);
    void EvalRotateInPlace(Ciphertext<DCRTPoly>& ciphertext, int32_t index);

    std::shared_ptr<void> EvalFastRotationPrecompute(const Ciphertext<DCRTPoly>& ct);
    Ciphertext<DCRTPoly> EvalFastRotation(const Ciphertext<DCRTPoly>& ct, int32_t index, uint32_t m, const std::shared_ptr<void>& precomp);
    Ciphertext<DCRTPoly> EvalFastRotationExt(const Ciphertext<DCRTPoly>& ct, int32_t index, const std::shared_ptr<void>& digits, bool addFirst);
    std::vector<Ciphertext<DCRTPoly>> EvalFastRotation(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, uint32_t m, const std::shared_ptr<void>& precomp);
    std::vector<Ciphertext<DCRTPoly>>
    EvalFastRotationExt(const Ciphertext<DCRTPoly>& ct, const std::vector<int32_t>& indices, const std::shared_ptr<void>& digits, bool addFirst);

    Ciphertext<DCRTPoly> EvalChebyshevSeries(const Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b);
    void EvalChebyshevSeriesInPlace(Ciphertext<DCRTPoly>& ct, std::vector<double>& coeffs, double a, double b);
    static std::vector<double> GetChebyshevCoefficients(std::function<double(double)>& func, double a, double b, size_t degree);

    Ciphertext<DCRTPoly> Rescale(const Ciphertext<DCRTPoly>& ciphertext);
    void RescaleInPlace(Ciphertext<DCRTPoly>& ciphertext);

    static void SetLevel(Ciphertext<DCRTPoly>& ct, size_t level);

    Ciphertext<DCRTPoly> EvalBootstrap(const Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations = 1, uint32_t precision = 0, bool prescaled = false);
    void EvalBootstrapInPlace(Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations = 1, uint32_t precision = 0, bool prescaled = false);
    Ciphertext<DCRTPoly> EvalBootstrapStCFirst(const Ciphertext<DCRTPoly>& ciphertext, uint32_t numIterations = 1, uint32_t precision = 0);

    Ciphertext<DCRTPoly> AccumulateSum(const Ciphertext<DCRTPoly>& ct, int slots, int stride = 1);
    void AccumulateSumInPlace(Ciphertext<DCRTPoly>& ct, int slots, int stride = 1);
    void AccumulateSumInPlace(Ciphertext<DCRTPoly>& ct, int slots, int stride, int start);

    void ConvolutionTransformInPlace(Ciphertext<DCRTPoly>& ct, int gStep, int bStep, const std::vector<Plaintext>& pts, const std::vector<int>& indexes, int stride = 1, int rowSize = 0);

    void SpecialConvolutionTransformInPlace(Ciphertext<DCRTPoly>& ct,
        int gStep,
        int bStep,
        const std::vector<Plaintext>& pts,
        Plaintext& mask,
        const std::vector<int>& indexes,
        int stride = 1,
        int maskRotationStride = 1,
        int rowSize = 0);

  public:

    std::any cpu;
    std::any gpu;

    bool loaded = false;

    std::vector<int> devices = { 0 };

    bool auto_load_plaintexts = false;

    bool auto_load_ciphertexts = true;

    std::weak_ptr<CryptoContextImpl<DCRTPoly>> self_reference;

    uint32_t multiplicative_depth = 0;

    std::vector<int32_t> rotation_indexes;

    std::vector<uint32_t> slots_bootstrap;

    SecretKeyDist keyDist = UNIFORM_TERNARY;

    std::map<uint32_t, fideslib::BootstrapMode> bootstrap_mode;

  private:

    void RecordBootstrapMode(uint32_t slot, fideslib::BootstrapMode mode);

    void CheckBootstrapModeConflict(uint32_t slot, fideslib::BootstrapMode mode) const;

    void CheckBootstrapMode(uint32_t slot, std::initializer_list<fideslib::BootstrapMode> allowed,
                            const char* who) const;

    void RequireBootstrapPrecomputation(uint32_t slot, const char* who) const;

    uint32_t ResolveBootstrapSlots(uint32_t slots) const;

  public:

    uint32_t CopyDeviceCiphertext(const CiphertextImpl<DCRTPoly>& ct);

    std::unordered_map<uint32_t, std::shared_ptr<void>> device_plaintexts;

    std::unordered_map<uint32_t, std::shared_ptr<void>> device_ciphertexts;

    uint32_t next_gpu_handle = 1;

    uint32_t RegisterDevicePlaintext(std::shared_ptr<void>&& p);
    uint32_t RegisterDeviceCiphertext(std::shared_ptr<void>&& c);
    std::shared_ptr<void>& GetDevicePlaintext(uint32_t handle);
    std::shared_ptr<void>& GetDeviceCiphertext(uint32_t handle);
    bool EvictDevicePlaintext(uint32_t handle);
    bool EvictDeviceCiphertext(uint32_t handle);

    void Synchronize() const;

    static std::vector<int> GetConvolutionTransformRotationIndices(int rowSize, int bStep, int stride, uint32_t gStep);
};
}

#endif
