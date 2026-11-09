#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/Plaintext.cuh"
#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;

#else
#include <source_location>
using sc = std::source_location;

#endif

namespace FIDESlib::CKKS {

void Plaintext::copyMetadata(const Plaintext& a) {
    assert(this->c0.getLevel() == a.c0.getLevel());
    this->slots = a.slots;
    this->encodedSlots = a.encodedSlots;
    this->NoiseLevel = a.NoiseLevel;
    this->NoiseFactor = a.NoiseFactor;
}

void Plaintext::addMetadata(const Plaintext& a, const Plaintext& b) {
    assert(this->c0.getLevel() == a.c0.getLevel());
    if (RESCALE_TECHNIQUE::FLEXIBLEAUTO == cc.rescaleTechnique || RESCALE_TECHNIQUE::FLEXIBLEAUTOEXT == cc.rescaleTechnique) {
        assert(a.c0.getLevel() == b.c0.getLevel());
        assert(a.NoiseFactor == b.NoiseFactor);
    }
    this->slots = std::max(a.slots, b.slots);
    this->encodedSlots = std::max(a.GetSlots(), b.GetSlots());
    assert(a.NoiseLevel == b.NoiseLevel);
    this->NoiseLevel = a.NoiseLevel;
    this->NoiseFactor = a.NoiseFactor;
}

void Plaintext::multMetadata(const Plaintext& a, const Plaintext& b) {
    assert(this->c0.getLevel() == a.c0.getLevel());
    if (RESCALE_TECHNIQUE::FLEXIBLEAUTO == cc.rescaleTechnique || RESCALE_TECHNIQUE::FLEXIBLEAUTOEXT == cc.rescaleTechnique) {
        assert(a.c0.getLevel() == b.c0.getLevel());
        assert(a.NoiseFactor == b.NoiseFactor);
    }
    this->slots = std::max(a.slots, b.slots);
    this->encodedSlots = std::max(a.GetSlots(), b.GetSlots());
    assert(a.NoiseLevel == b.NoiseLevel);
    this->NoiseLevel = a.NoiseLevel + b.NoiseLevel;
    this->NoiseFactor = a.NoiseFactor * b.NoiseFactor;
}

Plaintext::Plaintext(Context& cc)
: my_range(loc, LIFETIME), cc_((assert(cc != nullptr), HipNvtxStart(std::string{ sc::current().function_name() }.substr()), cc)), cc(*cc_),
  c0(this->cc, -1, false, true) {
    HipNvtxStop();
    c0.onSizeChanged = [] { HipNvtxLifetimeRefresh(Plaintext::loc); };
    HipNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });
}

Plaintext::Plaintext(Context& cc, const RawPlainText& raw)
: my_range(loc, LIFETIME), cc_((assert(cc != nullptr), HipNvtxStart(std::string{ sc::current().function_name() }.substr()), cc)), cc(*cc_),
  c0(this->cc, -1, false, true) {
    load(raw);
    HipNvtxStop();
    c0.onSizeChanged = [] { HipNvtxLifetimeRefresh(Plaintext::loc); };
    HipNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });
}

Plaintext::Plaintext(Plaintext&& pt) noexcept
: my_range(std::move(pt.my_range)), cc_(pt.cc_), cc(pt.cc), c0(std::move(pt.c0)), NoiseFactor(pt.NoiseFactor), NoiseLevel(pt.NoiseLevel),
  slots(pt.slots), encodedSlots(pt.encodedSlots) {

    HipNvtxLifetimeUnregisterBytes(loc, &pt);
    c0.onSizeChanged = [] { HipNvtxLifetimeRefresh(Plaintext::loc); };
    HipNvtxLifetimeRegisterBytes(loc, this, [this] { return this->getMemoryUsage(); });
}

Plaintext::~Plaintext() {

    HipNvtxLifetimeUnregisterBytes(loc, this);
}

uint64_t Plaintext::getMemoryUsage() const {
    return c0.getBytes();
}

void Plaintext::load(const RawPlainText& raw) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);
    NoiseFactor = raw.Noise;
    NoiseLevel = raw.NoiseLevel;

    slots = cc.GPUid.size() > 1 ? cc.N / 2 : raw.slots;
    encodedSlots = raw.slots > 0 ? raw.slots : static_cast<int>(cc.N / 2);

    c0.loadConstant(raw.sub_0, raw.moduli, slots, true);

}

void Plaintext::store(RawPlainText& raw) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);
    HIP_CHECK(hipDeviceSynchronize());

    raw.numRes = c0.getLevel() + 1;
    raw.sub_0.resize(raw.numRes);
    c0.store(raw.sub_0);
    raw.N = cc.N;
    c0.sync();

    raw.Noise = NoiseFactor;
    raw.NoiseLevel = NoiseLevel;
    raw.slots = GetSlots();
    HIP_CHECK(hipDeviceSynchronize());
}

void Plaintext::moddown() {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);
    c0.moddown(true, true);
}

void Plaintext::raiseDegreeToLevel(int targetLevel) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);

    const uint32_t numTowers  = static_cast<uint32_t>(c0.getLevel()) + 1;
    const uint32_t tNumTowers = static_cast<uint32_t>(targetLevel) + 1;
    const uint64_t q          = (tNumTowers - 1 < cc.prime.size())
                                    ? cc.prime[tNumTowers - 1].p
                                    : cc.specialPrime[tNumTowers - 1 - cc.prime.size()].p;
    std::vector<uint64_t> crtQ(numTowers);
    for (uint32_t i = 0; i < numTowers; ++i) {
        const uint64_t m = (i < cc.prime.size()) ? cc.prime[i].p : cc.specialPrime[i - cc.prime.size()].p;
        crtQ[i]          = q % m;
    }
    c0.multScalar(crtQ);
    NoiseLevel += 1;
    NoiseFactor *= cc.param.ScalingFactorReal.at(c0.getLevel());
}

bool Plaintext::adjustScaleAndLevel(const int scaleDegree, const int level, const double scaling_factor) {
    assert(scaleDegree == 2 ? cc.param.ScalingFactorReal[level - 1] * cc.param.ModReduceFactor[level] == cc.param.ScalingFactorRealBig[level] : true);

    uint32_t c1lvl = c0.getLevel();
    uint32_t c2lvl = level;
    uint32_t c1depth = this->NoiseLevel;
    uint32_t c2depth = scaleDegree;
    auto sizeQl1 = c1lvl + 1;

    if ((cc.rescaleTechnique == FIXEDMANUAL || cc.rescaleTechnique == FIXEDAUTO) && c1depth == c2depth) {
        if (c1lvl > c2lvl)
            this->dropToLevel(static_cast<int>(c2lvl), true);
        else if (c1lvl < c2lvl)
            return false;
        return true;
    }

    if (cc.rescaleTechnique == FIXEDAUTO) {
        if (c1lvl == c2lvl) {
            if (c1depth < c2depth) {
                this->raiseDegreeToLevel(static_cast<int>(c2lvl));
                return true;
            }
            return false;
        }
        if (c1lvl > c2lvl) {
            if (this->NoiseLevel == 2)
                this->rescale();
            else
                this->raiseDegreeToLevel(static_cast<int>(c2lvl));
            if (c0.getLevel() > static_cast<int32_t>(c2lvl))
                this->dropToLevel(static_cast<int>(c2lvl), true);
            return true;
        }
        return false;
    }

    if (c1lvl > c2lvl) {
        if (c1depth == 2) {
            if (c2depth == 2) {
                double scf1 = NoiseFactor;
                double scf2 = scaling_factor;
                double scf = cc.param.ScalingFactorReal[c1lvl];
                double q1 = cc.param.ModReduceFactor[sizeQl1 - 1];

                multScalar(scf2 / scf1 * q1 / scf);
                rescale();
                if (c0.getLevel() > static_cast<int32_t>(c2lvl)) {
                    this->dropToLevel(c2lvl, true);
                }

                assert(std::abs((NoiseFactor * scf2 / scf1 * q1 / scf - scaling_factor) / scaling_factor) < 0.001);
                NoiseFactor = scaling_factor;
            } else {
                if (c1lvl - 1 == c2lvl) {
                    rescale();
                } else {
                    double scf1 = NoiseFactor;
                    double scf2 = cc.param.ScalingFactorRealBig[c2lvl + 1];
                    double scf = cc.param.ScalingFactorReal[c1lvl];
                    double q1 = cc.param.ModReduceFactor[sizeQl1 - 1];
                    multScalar(scf2 / scf1 * q1 / scf);

                    rescale();
                    if (c0.getLevel() - 1 > static_cast<int32_t>(c2lvl)) {
                        this->dropToLevel(c2lvl + 1, true);

                    }
                    rescale();
                    assert(std::abs((NoiseFactor * scf2 / scf1 * q1 / scf - scaling_factor) / scaling_factor) < 0.001);

                    NoiseFactor = scaling_factor;
                }
            }
        } else {
            if (c2depth == 2) {
                double scf1 = NoiseFactor;
                double scf2 = scaling_factor;
                double scf = cc.param.ScalingFactorReal[c1lvl];
                multScalar(scf2 / scf1 / scf);
                this->dropToLevel(c2lvl, true);

                assert(std::abs((NoiseFactor * scf2 / scf1 / scf - scaling_factor) / scaling_factor) < 0.001);
                NoiseFactor = scf2;
            } else {
                double scf1 = NoiseFactor;
                double scf2 = cc.param.ScalingFactorRealBig[c2lvl + 1];
                double scf = cc.param.ScalingFactorReal[c1lvl];
                multScalar(scf2 / scf1 / scf);
                if (c1lvl - 1 > c2lvl) {
                    this->dropToLevel(c2lvl + 1, true);

                }
                rescale();
                assert(std::abs((NoiseFactor * scf2 / scf1 / scf - scaling_factor) / scaling_factor) < 0.001);
                NoiseFactor = scaling_factor;
            }
        }
        return true;
    } else if (c1lvl < c2lvl) {
        return false;
    } else {
        if (c1depth < c2depth) {
            multScalar(1.0, false);
        } else if (c2depth < c1depth) {
            return false;
        }
        return true;
    }
}

bool Plaintext::adjustPlaintextToCiphertext(const Plaintext& p, const Ciphertext& c) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);

    if (cc.rescaleTechnique == FIXEDAUTO || cc.rescaleTechnique == FLEXIBLEAUTO || cc.rescaleTechnique == FLEXIBLEAUTOEXT) {
        if (this != &p)
            this->copy(p);
        return adjustScaleAndLevel(c.NoiseLevel, c.getLevel(), c.NoiseFactor);
    }
    return false;
}

void Plaintext::copy(const Plaintext& p) {
    assert(slots == 0 || slots == p.slots);
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);
    this->c0.copy(p.c0, true, p.slots * 2);
    this->copyMetadata(p);
}

void Plaintext::multScalar(double c, bool rescale) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);

    auto elem = cc.ElemForEvalMult(c0.getLevel(), c);

    c0.multScalar(elem);

    if (rescale) {
        c0.rescale(slots);
    }

    NoiseLevel += 1;
    NoiseFactor *= cc.param.ScalingFactorReal.at(c0.getLevel() + rescale);
    if (rescale) {
        NoiseFactor /= cc.param.ModReduceFactor.at(c0.getLevel() + rescale);
        NoiseLevel -= 1;
    }
}

void Plaintext::rotate_hoisted(const std::vector<int>& indexes, std::vector<Plaintext*>& results) {
    assert(indexes.size() == results.size() && "rotate_hoisted: mismatched indexes and results sizes");
    CKKS::SetCurrentContext(cc_);
    assert(2 * slots == cc.N);

    for (size_t i = 0; i < indexes.size(); ++i) {
        int index = indexes[i];
        if (index == 0) {
            results[i]->copy(*this);
        } else {

            results[i]->c0.grow(this->c0.getLevel());
            results[i]->c0.dropToLevel(this->c0.getLevel());
            results[i]->copyMetadata(*this);
            results[i]->c0.automorph(index, &this->c0, slots);

        }
    }
}

#if false
void Plaintext::multPt(const Plaintext& b, bool rescale) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());

    if (cc.rescaleTechnique == Context::FIXEDAUTO || cc.rescaleTechnique == Context::FLEXIBLEAUTO ||
        cc.rescaleTechnique == Context::FLEXIBLEAUTOEXT) {
        if (NoiseLevel == 2)
            this->rescale();
    }

    if (cc.rescaleTechnique == Context::FIXEDAUTO || cc.rescaleTechnique == Context::FLEXIBLEAUTO ||
        cc.rescaleTechnique == Context::FLEXIBLEAUTOEXT) {

        if (!hasSameScalingFactor(b)) {
            Plaintext b_(cc);
            if (NoiseLevel == 2)
                this->rescale();
            if (b_.NoiseLevel == 2)
                b_.rescale();
            multPt(b_, rescale);
            return;
        }
    }

    assert(NoiseLevel < 2);
    assert(b.NoiseLevel < 2);
    c0.multPt(b.c0, rescale && cc.rescaleTechnique == CKKS::Context::FIXEDMANUAL);

    NoiseLevel += b.NoiseLevel;
    NoiseFactor *= b.NoiseFactor;
    if (rescale && cc.rescaleTechnique == CKKS::Context::FIXEDMANUAL) {
        NoiseFactor /= cc.param.ModReduceFactor.at(c0.getLevel() + 1);
        NoiseLevel -= 1;
    }
}

void Plaintext::addPt(const Plaintext& c) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());

    c0.add(c.c0);
}

#endif

void Plaintext::rescale() {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);

    assert(this->NoiseLevel >= 2);

    c0.rescale(slots);

    NoiseFactor /= cc.param.ModReduceFactor.at(c0.getLevel() + 1);
    NoiseLevel -= 1;
}

void Plaintext::automorph(const int index) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);

    if (index != 0) {
        auto& aux = cc.getModdownAux(0);
        aux.setLevel(c0.getLevel());
        aux.automorph(index, &c0, slots);
        c0.copy(aux, true, 2 * slots);
    }
}

void Plaintext::dropToLevel(const int level, bool skip_adjust) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());
    CKKS::SetCurrentContext(cc_);
    if (c0.getLevel() <= level)
        return;
    if (!skip_adjust && (cc.rescaleTechnique == FLEXIBLEAUTO || cc.rescaleTechnique == FLEXIBLEAUTOEXT)) {
        assert(NoiseLevel == 1 || NoiseLevel == 2);
        bool ok = adjustScaleAndLevel(
            this->NoiseLevel, level, this->NoiseLevel == 1 ? cc.param.ScalingFactorReal[level] : cc.param.ScalingFactorReal[level] * cc.param.ScalingFactorReal[level]);
        assert(ok);
        (void)ok;
    } else {
        c0.dropToLevel(level);
    }
}

void Plaintext::multPt(const Plaintext& b1, const Plaintext& b, bool rescale) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());

    this->copy(b1);
    this->dropToLevel(std::min(b.c0.getLevel(), b1.c0.getLevel()), false);
    multPt(b, rescale);
    if (rescale && NoiseLevel > 1) {
        this->rescale();
    }
}

void Plaintext::multPt(const Plaintext& b, bool rescale) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());

    constexpr bool PRINT = false;
    if (cc.rescaleTechnique == CKKS::FIXEDAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT) {
        if constexpr (PRINT)
            std::cout << "multPt: Rescale input ciphertext" << std::endl;
        if (NoiseLevel > 1)
            this->rescale();
    }
    if (cc.rescaleTechnique == CKKS::FLEXIBLEAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT) {
        if constexpr (PRINT)
            std::cout << "multPt: Rescale input ciphertext" << std::endl;

        if (b.c0.getLevel() > c0.getLevel()) {
            Plaintext b_(cc_);
            b_.copy(b);
            if (b_.NoiseLevel == 2)
                b_.rescale();
            if (b_.c0.getLevel() > c0.getLevel()) {
                b_.dropToLevel(c0.getLevel(), false);
            }
            multPt(b_, rescale);
            return;
        }
    }

    assert(NoiseLevel < 2);
    assert(b.NoiseLevel < 2);

    assert(this->slots >= b.slots);
    c0.multPt(b.c0, false, b.slots);

    this->multMetadata(*this, b);

    if (rescale && NoiseLevel > 1) {
        this->rescale();
    }
}

void Plaintext::subPt(const Plaintext& c) {
    HipNvtxRange r(std::string{ sc::current().function_name() }.substr());

    assert(NoiseLevel == c.NoiseLevel);

    assert(this->slots >= c.slots);
    c0.sub(c.c0, c.slots);
    this->addMetadata(*this, c);
}

}
