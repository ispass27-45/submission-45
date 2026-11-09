#ifndef GPUCKKS_KEYSWITCHINGKEY_CUH
#define GPUCKKS_KEYSWITCHINGKEY_CUH

#include <cinttypes>
#include <vector>

#include "RNSPoly.cuh"
#include "openfhe-interface/RawCiphertext.cuh"

namespace FIDESlib {
namespace CKKS {
class KeySwitchingKey {
    static constexpr const char* loc{ "KeySwitchingKey" };
    HipNvtxRange my_range;

  public:
    KeyHash keyID;
    Context& cc;
    RNSPoly a;
    RNSPoly b;

    explicit KeySwitchingKey(Context& cc);
    KeySwitchingKey(KeySwitchingKey&& k) noexcept;
    ~KeySwitchingKey();

    void Initialize(RawKeySwitchKey& rkk);

    void InitializeSparse(RawKeySwitchKey& rkk);

    uint64_t getMemoryUsage() const;
};
}
}

#endif
