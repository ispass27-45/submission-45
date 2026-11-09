#ifndef FIDESLIB_CKKS_PLAINTEXT_CUH
#define FIDESLIB_CKKS_PLAINTEXT_CUH

#include "RNSPoly.cuh"
#include "openfhe-interface/RawCiphertext.cuh"

namespace FIDESlib::CKKS {

class Plaintext {
    static constexpr const char* loc{ "Plaintext" };
    HipNvtxRange my_range;

  public:
    Context& cc_;
    ContextData& cc;
    RNSPoly c0;
    double NoiseFactor = 0;
    int NoiseLevel = 1;
    int slots = 0;
    int encodedSlots = 0;
    int GetSlots() const {
        return encodedSlots ? encodedSlots : slots;
    }

    Plaintext(Plaintext&& pt) noexcept;
    ~Plaintext();

    void copyMetadata(const Plaintext& a);

    void addMetadata(const Plaintext& a, const Plaintext& b);

    void multMetadata(const Plaintext& a, const Plaintext& b);

    explicit Plaintext(Context& cc);

    Plaintext(Context& cc, const RawPlainText& raw);

    void load(const RawPlainText& raw);

    void store(RawPlainText& raw);

    void copy(const Plaintext& p);

    void rescale();

    void raiseDegreeToLevel(int targetLevel);

    void multScalar(double c, bool rescale = false);

    void rotate_hoisted(const std::vector<int>& indexes, std::vector<Plaintext*>& results);

    void moddown();
    bool adjustScaleAndLevel(int scaleDegree, int level, double scaling_factor);

    bool adjustPlaintextToCiphertext(const Plaintext& p, const Ciphertext& c);

    void automorph(const int index);

    void dropToLevel(const int level, bool skip_adjust);

    void addPt(const Plaintext& b);
    void addPt(const Plaintext& b, const Plaintext& b2);
    void subPt(const Plaintext& c);
    void multPt(const Plaintext& b, bool rescale = false);
    void multPt(const Plaintext& b1, const Plaintext& b, bool rescale = false);

    uint64_t getMemoryUsage() const;
};
}
#endif
