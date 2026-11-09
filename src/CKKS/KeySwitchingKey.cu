#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/RNSPoly.cuh"
#include <source_location>
#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;

#else
#include <source_location>
using sc = std::source_location;

#endif

namespace FIDESlib::CKKS {
void KeySwitchingKey::Initialize(RawKeySwitchKey& rkk) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc);
    keyID = rkk.keyid;

    a.generateDecompAndDigit(true);
    b.generateDecompAndDigit(true);
    if (cc->GPUid.size() > 1) {
        a.grow(cc->L, false, true);
        b.grow(cc->L, false, true);
    }
    a.loadDecompDigit(rkk.r_key[0], rkk.r_key_moduli[0]);
    b.loadDecompDigit(rkk.r_key[1], rkk.r_key_moduli[1]);

    HIP_CHECK(hipDeviceSynchronize());
}

void KeySwitchingKey::InitializeSparse(RawKeySwitchKey& rkk) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc);
    keyID = rkk.keyid;

    assert(!rkk.r_key.empty() && !rkk.r_key[0].empty());
    a.load(rkk.r_key[0][0], rkk.r_key_moduli[0][0]);
    b.load(rkk.r_key[1][0], rkk.r_key_moduli[1][0]);

    HIP_CHECK(hipDeviceSynchronize());
}

KeySwitchingKey::KeySwitchingKey(Context& cc)
: my_range(loc, LIFETIME), keyID(""), cc((assert(cc != nullptr), HipNvtxStart(std::string{ sc::current().function_name() }.substr()), cc)),
  a(*cc, -1, false, true), b(*cc, -1, false, true) {
    HipNvtxStop();
    a.onSizeChanged = [] { HipNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    b.onSizeChanged = [] { HipNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    HipNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });

}

KeySwitchingKey::KeySwitchingKey(KeySwitchingKey&& k) noexcept
: my_range(std::move(k.my_range)), keyID(std::move(k.keyID)), cc(k.cc), a(std::move(k.a)), b(std::move(k.b)) {

    HipNvtxLifetimeUnregisterBytes(loc, &k);
    a.onSizeChanged = [] { HipNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    b.onSizeChanged = [] { HipNvtxLifetimeRefresh(KeySwitchingKey::loc); };
    HipNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });
}

KeySwitchingKey::~KeySwitchingKey() {

    HipNvtxLifetimeUnregisterBytes(loc, this);
}

uint64_t KeySwitchingKey::getMemoryUsage() const {
    return a.getBytes() + b.getBytes();
}
}
