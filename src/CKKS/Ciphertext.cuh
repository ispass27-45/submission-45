#ifndef FIDESLIB_CKKS_CIPHERTEXT_CUH
#define FIDESLIB_CKKS_CIPHERTEXT_CUH

#include "RNSPoly.cuh"
#include "forwardDefs.cuh"
#include "openfhe-interface/RawCiphertext.cuh"
#include <complex>
#include <source_location>

namespace FIDESlib::CKKS {

extern bool hoistRotateFused;

class Ciphertext {

    static constexpr const char* loc{ "Ciphertext" };

    HipNvtxRange my_range;

  public:

    KeyHash keyID{ "" };

    Context cc_;

    ContextData& cc;

    RNSPoly c0, c1;

    double NoiseFactor = 0;

    int NoiseLevel = { 1 };

    int slots = 0;

    Ciphertext(Ciphertext&& ct_moved) noexcept;
    Ciphertext& operator=(Ciphertext&& ct_moved) noexcept;

    explicit Ciphertext(const Context& cc);

    Ciphertext(const Context& cc, const RawCipherText& rawct);

    ~Ciphertext();

    void copyMetadata(const Ciphertext& a);

    void addMetadata(const Ciphertext& a, const Ciphertext& b);

    void addMetadata(const Ciphertext& a, const Plaintext& b);

    void multMetadata(const Ciphertext& a, const Ciphertext& b);

    void multMetadata(const Ciphertext& a, const Plaintext& b);

    int normalyzeIndex(int index) const;

    void load(const RawCipherText& rawct);

    void store(RawCipherText& rawct);

    void add(const Ciphertext& b);
    void addMutable(Ciphertext& b);

    void sub(const Ciphertext& b);
    void subMutable(Ciphertext& b);

    void addPt(const Plaintext& b);
    void addPtMutable(Plaintext& b);

    void subPt(const Plaintext& pt);
    void subPtMutable(Plaintext& b);

    void addScalar(const double c);

    void addScalar(const std::complex<double> c);

    bool adjustCiphertextToPlaintext(const Plaintext& plaintext);

    void multPt(const Plaintext& b, bool rescale = false, bool ignore_scales = false);
    void multPtMutable(Plaintext& b, bool rescale = false);

    void multPt(const Ciphertext& c, const Plaintext& b, bool rescale = false);
    void multPtMutable(const Ciphertext& c, Plaintext& b, bool rescale = false);

    void addMultPt(const Ciphertext& c, const Plaintext& b, bool rescale = false);

    void mult(const Ciphertext& b, bool rescale = false, bool moddown = true);
    void multMutable(Ciphertext& b, bool rescale = false, bool moddown = true);

    void mult(const Ciphertext& b, const Ciphertext& c, bool rescale = false);
    void multMutable(Ciphertext& b, Ciphertext& c, bool rescale = false);

    void multScalarNoPrecheck(const double c, bool rescale = false);

    void multScalar(const double c, bool rescale = false);

    void multScalar(const Ciphertext& b, const double c, bool rescale = false);

    void multScalar(const std::complex<double> c, bool rescale = false);

    void multScalar(const std::complex<double> c, int target_level);

    void multScalar(const Ciphertext& b, const std::complex<double> c, bool rescale = false);

    void multScalar(const Ciphertext& b, const std::complex<double> c, int target_level);

    void square(bool rescale = false);

    void square(const Ciphertext& src, bool rescale = false);

    void rotate(const int index, bool moddown = true);

    void rotate(const Ciphertext& c, const int index);

    void conjugate(const Ciphertext& c);

    void modDown(bool free = false);

    void modUp();

    void rescaleInternal();
    void rescale();

    void raiseDegreeToLevel(int targetLevel);

    void addMutable(const Ciphertext& b, Ciphertext& c);
    void addMutable(Ciphertext& b, const Ciphertext& c);

    void growToLevel(int level);

    void dropToLevel(int level, bool skip_adjust = false);

    [[nodiscard]] int32_t getLevel() const;

    void automorph(const int index, const int br);

    void automorph_multi(const int index, const int br);

    void extend(bool init = true);

    void rotate_hoisted(const std::vector<int>& indexes, std::vector<Ciphertext*> results, bool ext);

    void evalLinearWSumMutable(uint32_t n, const std::vector<Ciphertext*>& ctxs, std::vector<double> weights);

    template <typename T>
    void evalPartialLinearWSumWithBias(const std::vector<Ciphertext*>& ctxs, std::vector<T> weights, T bias, int limit = 0, int target_level = -1, int rescale = true);

    static std::vector<Ciphertext>
    evalMultiplePartialLinearWSumWithBias(const std::vector<Ciphertext*>& ctxs, std::vector<std::vector<double>> weights, std::vector<int> target_level, int rescale);

    static std::vector<Ciphertext>
    evalMultiplePartialLinearWSumWithBias(const std::vector<Ciphertext*>& ctxs,
        std::vector<std::vector<std::complex<double>>> weights, std::vector<int> target_level, int rescale);

    void addMultScalar(const Ciphertext& ciphertext, double d);

    void addScalar(const Ciphertext& b, double c);

    void addScalar(const Ciphertext& b, const std::complex<double> c);

    void add(const Ciphertext& ciphertext, const Ciphertext& ciphertext1);
    void addMutable(Ciphertext& b, Ciphertext& c);

    void sub(const Ciphertext& ciphertext, const Ciphertext& ciphertext1);
    void subMutable(const Ciphertext& ciphertext, Ciphertext& ciphertext1);
    bool adjustScaleAndLevel(int scaleDegree, int level, double scaling_factor);

    void copy(const Ciphertext& ciphertext);

    void addPt(const Ciphertext& ciphertext, const Plaintext& plaintext);
    void addPtMutable(const Ciphertext& ciphertext, Plaintext& plaintext);

    void reinterpretContext(const Ciphertext& ciphertext);

    void keySwitch(const KeySwitchingKey& ksk);

    void keySwitchSparse(const KeySwitchingKey& ksk);

    bool adjustForAddOrSub(const Ciphertext& ciphertext);

    bool adjustForMult(const Ciphertext& ciphertext);

    [[nodiscard]] bool hasSameScalingFactor(const Plaintext& b) const;
    void negate();
    void negate(const Ciphertext& ciphertext);

    static void clearOpRecord();

    static void printOpRecord();

    void dotProductPt(Ciphertext* ciphertexts, Plaintext* plaintexts, const int n, bool ext);

    void dotProductPt(Ciphertext* ciphertexts, Plaintext** plaintexts, const int n, bool ext);

    void dotProductPt(Ciphertext** ciphertexts, Plaintext** plaintexts, const int n, bool ext);
    void dotProduct(const std::vector<Ciphertext*>& a, const std::vector<Ciphertext*>& b, bool ext);

    void multMonomial(int power);

    uint64_t getMemoryUsage() const;
};

}

#endif
