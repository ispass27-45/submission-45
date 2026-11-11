#include "CKKS/AccumulateBroadcast.cuh"
#include "CKKS/ApproxModEval.cuh"
#include "CKKS/Bootstrap.cuh"
#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/CoeffsToSlots.cuh"
#include "CKKS/Context.cuh"
#include <stdexcept>
#include <string>
#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;
#else
#include <source_location>
using sc = std::source_location;
#endif

using namespace FIDESlib::CKKS;

constexpr bool PRINT = false;

namespace {

void waitBootstrapInput(Ciphertext& ct) {
    if (ct.c0.GPU.size() != 1)
        return;
    static hipEvent_t ready[FIDESlib::MAXD][2] = {};
    for (int c = 0; c < 2; ++c)
        for (auto& part : (c ? ct.c1 : ct.c0).GPU) {
            hipEvent_t& ev = ready[part.device][c];
            HIP_CHECK(hipSetDevice(part.device));
            if (!ev)
                HIP_CHECK(hipEventCreateWithFlags(&ev, hipEventDisableTiming));
            HIP_CHECK(hipEventRecord(ev, part.s.ptr()));
        }
    for (int c = 0; c < 2; ++c)
        for (auto& part : (c ? ct.c1 : ct.c0).GPU)
            HIP_CHECK(hipEventSynchronize(ready[part.device][c]));
}
}

void FIDESlib::CKKS::BootstrapCPUraise(Ciphertext& ctxt,
    const int slots,
    std::shared_ptr<lbcrypto::CryptoContextImpl<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<expdtype>>>>>& CPUcc,
    lbcrypto::KeyPair<lbcrypto::DCRTPoly> keys,
    const bool prescaled) {
    HipNvtxRange r(sc::current().function_name());

    FIDESlib::CKKS::Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    Ciphertext aux(cc_);
    bool isLT = cc.GetBootPrecomputation(slots).LT.slots == slots;

    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q;

    if constexpr (PRINT) {
        std::cout << "q: " << q << " ";
        std::cout << qDouble << std::endl;
    }
    const auto p = cc.param.raw->p;
    double powP = pow(2, p);

    if constexpr (PRINT) {
        std::cout << "p: " << p << std::endl;
    }
    int32_t deg = std::round(std::log2(qDouble / powP));

    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;
    if constexpr (PRINT)
        std::cout << cc.GetBootPrecomputation(slots).correctionFactor << " " << deg << std::endl;
    double post = std::pow(2, static_cast<double>(deg));

    double pre = 1. / post;
    uint64_t scalar = std::llround(post);

    {

        ModRaise(ctxt, slots, correction, prescaled);

        double k = cc.GetBootK();

        double constantEvalMult = pre * (1.0 / (k * cc.N));

        if constexpr (PRINT)
            std::cout << "mult: " << constantEvalMult << std::endl;
        ctxt.multScalar(constantEvalMult, false);

        if constexpr (PRINT) {
            std::cout << "Raise scaled ";
            for (auto& j : ctxt.c0.GPU) {
                HIP_CHECK(hipSetDevice(j.device));
                for (auto& i : j.limb) {
                    SWITCH(i, printThisLimb(1));
                }
            }
            std::cout << std::endl;
        }

        Accumulate(ctxt, cc.GetBootPrecomputation(slots).accumulate_bStep, slots, cc.N / 2 / slots);

        if (cc.N / 2 == ctxt.slots)
            ctxt.slots = slots;
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    if (isLT) {
        EvalLinearTransform(ctxt, slots, false);
    } else {

        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, false);
        ctxt.slots = slots;
    }

    if (cc.N / 2 == slots) {
        aux.conjugate(ctxt);
        Ciphertext ctxtEncI(cc_);
        ctxtEncI.sub(ctxt, aux);
        ctxt.add(aux);
        ctxtEncI.multMonomial(3 * 2 * cc.N / 4);
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxtEncI.rescaleInternal();

        approxModReduction(ctxt, ctxtEncI, cc.GetEvalKey(ctxt.keyID), scalar);
    } else {
        aux.conjugate(ctxt);
        ctxt.add(aux);
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        approxModReductionSparse(ctxt, scalar);
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    if (isLT) {
        EvalLinearTransform(ctxt, slots, true);
    } else {

        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, true);
        ctxt.slots = slots;
    }

    if (cc.N / 2 != slots) {
        aux.rotate(ctxt, slots);
        ctxt.add(aux);
    }

    uint64_t corFactor = (uint64_t)1 << std::llround(correction);
    multIntScalar(ctxt, corFactor);
    if constexpr (PRINT) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "End bootstrap ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(2));
            }
        }
        std::cout << std::endl;
        HIP_CHECK(hipDeviceSynchronize());
    }
}

namespace FIDESlib::CKKS {
static void BootstrapSingle(Ciphertext& ctxt, const int slots, const bool prescaled) {
    HipNvtxRange r(sc::current().function_name());

    constexpr bool SPARSE_PLAINTEXT_BOOT = true;
    assert(slots >= ctxt.slots);
    int old_slots = ctxt.slots;

    FIDESlib::CKKS::Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    Ciphertext aux(cc_);
    bool isLT = cc.GetBootPrecomputation(slots).LT.slots == slots;

    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q;

    if constexpr (PRINT) {
        std::cout << "q: " << q << " ";
        std::cout << qDouble << std::endl;
    }
    const auto p = cc.param.raw->p;
    double powP = pow(2, p);

    if constexpr (PRINT) {
        std::cout << "p: " << p << std::endl;
    }
    int32_t deg = std::round(std::log2(qDouble / powP));

    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;
    if constexpr (PRINT)
        std::cout << cc.GetBootPrecomputation(slots).correctionFactor << " " << deg << std::endl;
    double post = std::pow(2, static_cast<double>(deg));

    double pre = 1. / post;
    uint64_t scalar = std::llround(post);

    bool sparse_encaps = cc.GetBootPrecomputation(slots).sparse_encaps;

    {
        ModRaise(ctxt, slots, correction, prescaled, sparse_encaps);

        double k = cc.GetBootK();

        double constantEvalMult = pre * (1.0 / (k * cc.N));

        if constexpr (PRINT)
            std::cout << "mult: " << constantEvalMult << std::endl;
        ctxt.multScalar(constantEvalMult, false);
        if (MODRAISE_WITH_P0) {
            ctxt.rescaleInternal();

        }

        if constexpr (PRINT) {
            std::cout << "Raise scaled ";
            for (auto& j : ctxt.c0.GPU) {
                HIP_CHECK(hipSetDevice(j.device));
                for (auto& i : j.limb) {
                    SWITCH(i, printThisLimb(1));
                }
            }
            std::cout << std::endl;
        }

        Accumulate(ctxt, cc.GetBootPrecomputation(slots).accumulate_bStep, slots, cc.N / 2 / slots);
    }

    ctxt.slots = cc.N / 2 == slots ? slots : 2 * slots;

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    if (isLT) {
        EvalLinearTransform(ctxt, slots, false);
    } else {

        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, false);
        ctxt.slots = slots;
    }

    if (cc.N / 2 == slots) {
        aux.conjugate(ctxt);
        Ciphertext ctxtEncI(cc_);
        ctxtEncI.sub(ctxt, aux);
        ctxt.add(aux);
        ctxtEncI.multMonomial(3 * 2 * cc.N / 4);
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        else if (ctxt.NoiseLevel == 2)
            ctxt.rescaleInternal();
        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxtEncI.rescaleInternal();
        else if (ctxtEncI.NoiseLevel == 2)
            ctxtEncI.rescaleInternal();
        approxModReduction(ctxt, ctxtEncI, cc.GetEvalKey(ctxt.keyID), scalar);
    } else {
        aux.conjugate(ctxt);
        if (SPARSE_PLAINTEXT_BOOT) {
        }
        ctxt.add(aux);

        if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
        else if (ctxt.NoiseLevel == 2)
            ctxt.rescaleInternal();
        approxModReductionSparse(ctxt, scalar);
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    if (isLT) {
        EvalLinearTransform(ctxt, slots, true);
    } else {

        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, true);
        ctxt.slots = slots;
    }

    if (cc.N / 2 != slots) {
        ctxt.slots = 2 * slots;
        aux.rotate(ctxt, slots);
        ctxt.add(aux);
        ctxt.slots = slots;
    }

    uint64_t corFactor = (uint64_t)1 << std::llround(correction);
    multIntScalar(ctxt, corFactor);
    if constexpr (PRINT) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "End bootstrap ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(2));
            }
        }
        std::cout << std::endl;
        HIP_CHECK(hipDeviceSynchronize());
    }

    ctxt.slots = old_slots;
}
}

namespace FIDESlib::CKKS {

static void BootstrapIterativeImpl(Ciphertext& ctxt,
    const int slots,
    const bool prescaled,
    const uint32_t precision,
    void (*single)(Ciphertext&, int, bool),
    bool noiseAwareModReduce) {
    ContextData& cc = ctxt.cc;
    const Context& cc_ = ctxt.cc_;
    const uint32_t powerOfTwoModulus = 1u << precision;
    const int32_t initLevel = ctxt.getLevel();

    const auto modReduceAfterBootstrap = [&](Ciphertext& ct) {
        if (noiseAwareModReduce) {
            for (int d = ct.NoiseLevel - 1; d > 0; --d)
                ct.rescaleInternal();
        } else {
            ct.rescaleInternal();
        }
    };

    Ciphertext ctInitial(cc_);
    ctInitial.copy(ctxt);
    single(ctInitial, slots, prescaled);
    modReduceAfterBootstrap(ctInitial);
    multIntScalar(ctInitial, powerOfTwoModulus);

    if (ctInitial.getLevel() <= initLevel) {
        return;
    }

    Ciphertext ctScaledUp(cc_);
    ctScaledUp.copy(ctxt);
    if (cc.rescaleTechnique == CKKS::FIXEDMANUAL) {
        for (int d = ctScaledUp.NoiseLevel - 1; d > 0; --d) {
            ctScaledUp.rescaleInternal();
        }
    }
    multIntScalar(ctScaledUp, powerOfTwoModulus);

    Ciphertext ctScaledDown(cc_);
    ctScaledDown.copy(ctInitial);
    if (cc.rescaleTechnique == CKKS::FIXEDAUTO) {
        ctScaledDown.dropToLevel(initLevel);
    }

    Ciphertext ctBootstrappingError(cc_);
    ctBootstrappingError.copy(ctScaledDown);
    ctBootstrappingError.sub(ctScaledUp);

    single(ctBootstrappingError, slots, prescaled);
    modReduceAfterBootstrap(ctBootstrappingError);

    ctxt.copy(ctInitial);
    ctxt.sub(ctBootstrappingError);

    ctxt.multScalarNoPrecheck(1.0 / static_cast<double>(powerOfTwoModulus), false);
}

static void DepleteForStCFirst(Ciphertext& ctxt, const int slots) {
    ContextData& cc = ctxt.cc;
    const int expectedLevel = cc.GetBootPrecomputation(slots).lvlbDec + 1 +
        (cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT ? 1 : 0);

    if (ctxt.getLevel() < expectedLevel + ctxt.NoiseLevel - 1) {
        throw std::runtime_error("Not enough levels to perform Bootstrapping.");
    }

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }
    const int32_t ctxtLvl = ctxt.getLevel();

    if (cc.rescaleTechnique == CKKS::FIXEDMANUAL || cc.rescaleTechnique == CKKS::FIXEDAUTO) {

        if (ctxtLvl > expectedLevel) {
            ctxt.dropToLevel(expectedLevel,  true);
        }
        return;
    }

    constexpr uint32_t compositeDegree = 1;
    if (ctxtLvl > expectedLevel) {
        double scf2 = ctxt.NoiseFactor;
        double scf1 = cc.param.ScalingFactorRealBig[expectedLevel + compositeDegree];
        double scf = cc.param.ScalingFactorReal[ctxtLvl];
        double targetScf = cc.param.ScalingFactorReal[expectedLevel];
        ctxt.multScalarNoPrecheck(scf1 / scf2 / scf, false);
        if (ctxt.getLevel() - (ctxt.NoiseLevel - 1) > expectedLevel) {

            ctxt.dropToLevel(expectedLevel + ctxt.NoiseLevel - 1,  true);
        }
        for (int d = 1; d < ctxt.NoiseLevel; ++d) {
            ctxt.rescaleInternal();
        }
        ctxt.NoiseFactor = targetScf;
    } else {
        for (int d = 1; d < ctxt.NoiseLevel; ++d) {
            ctxt.rescaleInternal();
        }
    }
}

static void BootstrapStCSingle(Ciphertext& ctxt, const int slots, const bool prescaled) {
    HipNvtxRange r(sc::current().function_name());

    assert(slots >= ctxt.slots);
    const int old_slots = ctxt.slots;

    Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    Ciphertext aux(cc_);
    const bool isLT = cc.GetBootPrecomputation(slots).LT.slots == slots;

    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q;
    const auto p = cc.param.raw->p;
    double powP = pow(2, p);
    int32_t deg = std::round(std::log2(qDouble / powP));
    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;
    double post = std::pow(2, static_cast<double>(deg));
    double pre = 1. / post;
    uint64_t scalar = std::llround(post);
    bool sparse_encaps = cc.GetBootPrecomputation(slots).sparse_encaps;

    DepleteForStCFirst(ctxt, slots);
    if (isLT) {
        EvalLinearTransform(ctxt, slots, true);
    } else {

        if (cc.N / 2 != slots)
            ctxt.slots = 2 * slots;
        EvalCoeffsToSlots(ctxt, slots, true);
        ctxt.slots = slots;
    }

    if (cc.N / 2 != slots && !cc.GetBootPrecomputation(slots).isComplex) {
        ctxt.slots = 2 * slots;
        aux.rotate(ctxt, slots);
        ctxt.add(aux);
        ctxt.slots = slots;
    }

    ModRaise(ctxt, slots, correction, prescaled, sparse_encaps);

    double k = cc.GetBootK();
    double constantEvalMult = pre * (1.0 / (k * cc.N));
    ctxt.multScalar(constantEvalMult, false);
    if (MODRAISE_WITH_P0) {
        ctxt.rescaleInternal();
    }

    Accumulate(ctxt, cc.GetBootPrecomputation(slots).accumulate_bStep, slots, cc.N / 2 / slots);

    ctxt.slots = cc.N / 2 == slots ? slots : 2 * slots;

    if (ctxt.NoiseLevel == 2) {
        ctxt.rescaleInternal();
    }

    if (isLT) {
        EvalLinearTransform(ctxt, slots, false);
    } else {
        EvalCoeffsToSlots(ctxt, slots, false);
    }

    aux.conjugate(ctxt);
    ctxt.add(aux);
    if (cc.rescaleTechnique == CKKS::FIXEDMANUAL)
        ctxt.rescaleInternal();
    else if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();
    approxModReductionSparse(ctxt, scalar);

    uint64_t corFactor = (uint64_t)1 << std::llround(correction);
    multIntScalar(ctxt, corFactor);

    ctxt.slots = old_slots;
}

}

void FIDESlib::CKKS::Bootstrap(Ciphertext& ctxt, const int slots, const bool prescaled) {
    Bootstrap(ctxt, slots, prescaled,  1,  0);
}

void FIDESlib::CKKS::Bootstrap(Ciphertext& ctxt,
    const int slots,
    const bool prescaled,
    const uint32_t numIterations,
    const uint32_t precision) {
    HipNvtxRange r(sc::current().function_name());
    waitBootstrapInput(ctxt);

    const auto& pre = ctxt.cc.GetBootPrecomputation(slots);
    if (pre.isFBT || pre.isFEFunc) {
        throw std::invalid_argument(std::string("CKKS Bootstrap: slots=") + std::to_string(slots) +
                                    " is configured for a reserved mode, not the standard bootstrap.");
    }

    if (pre.btsfirstboot) {
        BootstrapStCFirst(ctxt, slots, prescaled, numIterations, precision);
        return;
    }

    if (numIterations != 1 && numIterations != 2) {
        throw std::invalid_argument("CKKS Bootstrapping only supported for 1 or 2 iterations.");
    }
    if (numIterations == 1) {
        BootstrapSingle(ctxt, slots, prescaled);
        return;
    }
    BootstrapIterativeImpl(ctxt, slots, prescaled, precision, &BootstrapSingle,  false);
}

void FIDESlib::CKKS::BootstrapStCFirst(Ciphertext& ctxt, const int slots, const bool prescaled) {
    BootstrapStCFirst(ctxt, slots, prescaled,  1,  0);
}

void FIDESlib::CKKS::BootstrapStCFirst(Ciphertext& ctxt,
    const int slots,
    const bool prescaled,
    const uint32_t numIterations,
    const uint32_t precision) {
    HipNvtxRange r(sc::current().function_name());
    waitBootstrapInput(ctxt);

    const auto& pre = ctxt.cc.GetBootPrecomputation(slots);
    if (pre.isFBT || pre.isFEFunc) {
        throw std::invalid_argument(
            "CKKS BootstrapStCFirst: slots=" + std::to_string(slots) +
            " is configured for a reserved mode, not the standard bootstrap.");
    }
    if (!pre.btsfirstboot) {
        throw std::invalid_argument(
            "CKKS BootstrapStCFirst: slots=" + std::to_string(slots) +
            " was not set up with EvalBootstrapSetup(btsfirstboot=true); the SlotsToCoeffs-first pipeline "
            "needs the decode-first precomputation.");
    }

    if (numIterations != 1 && numIterations != 2) {
        throw std::invalid_argument("CKKS Bootstrapping only supported for 1 or 2 iterations.");
    }
    if (numIterations == 1) {
        BootstrapStCSingle(ctxt, slots, prescaled);
        return;
    }
    BootstrapIterativeImpl(ctxt, slots, prescaled, precision, &BootstrapStCSingle,  true);
}

double FIDESlib::CKKS::GetPreScaleFactor(Context& cc_, int slots) {
    ContextData& cc = *cc_;
    SetCurrentContext(cc_);

    uint64_t q = cc.prime[0].p;
    double qDouble = (double)q;

    if constexpr (PRINT) {
        std::cout << "q: " << q << " ";
        std::cout << qDouble << std::endl;
    }
    const auto p = cc.param.raw->p;
    double powP = pow(2, p);

    if constexpr (PRINT) {
        std::cout << "p: " << p << std::endl;
    }
    int32_t deg = std::round(std::log2(qDouble / powP));

    uint32_t correction = cc.GetBootPrecomputation(slots).correctionFactor - deg;

    double res = 0.0;
    if (cc.rescaleTechnique == CKKS::FLEXIBLEAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT) {
        uint32_t lvl = cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT;
        double targetSF = cc.param.ScalingFactorReal[cc.L - lvl];
        double sourceSF = cc.param.ScalingFactorReal[1];
        uint32_t numTowers = 2;
        double modToDrop = static_cast<double>(cc.prime.at(numTowers - 1).p);

        double adjustmentFactor = (targetSF / sourceSF) * (modToDrop / sourceSF);
        double pow = std::pow((double)2.0, (double)-1.0 * (double)correction);
        adjustmentFactor *= pow;
        if constexpr (PRINT)
            std::cout << adjustmentFactor << std::endl;
        res = adjustmentFactor;
    } else {

        res = std::pow((double)2.0, (double)-1.0 * (double)correction);
    }

    return res;
}

void FIDESlib::CKKS::ModRaise(Ciphertext& ctxt, const int slots, const uint32_t correction, const bool prescaled, const bool sparse_encaps) {
    HipNvtxRange r(sc::current().function_name());
    ContextData& cc = ctxt.cc;

    if (!prescaled) {
        assert(ctxt.getLevel() - ctxt.NoiseLevel + 1 >= 1);
    } else {
        assert(ctxt.getLevel() - ctxt.NoiseLevel + 1 == 0);
    }

    if constexpr (PRINT) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "Initial ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb)
                SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
        HIP_CHECK(hipDeviceSynchronize());

    }
    if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();
    if constexpr (PRINT) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "Initial 2 ";

        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb)
                SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
        std::cout << correction << std::endl;
        std::cout << std::pow((double)2.0, (double)-1.0 * (double)correction) << std::endl;
        HIP_CHECK(hipDeviceSynchronize());

    }

    double targetSF = ctxt.NoiseFactor;
    if (cc.rescaleTechnique == CKKS::FLEXIBLEAUTO || cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT) {
        uint32_t lvl = cc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT;
        if (MODRAISE_WITH_P0) {
            targetSF = cc.param.ScalingFactorReal[cc.L - lvl];
        } else {
            targetSF = cc.param.ScalingFactorReal[cc.L - lvl];
        }
        double sourceSF = ctxt.NoiseFactor;
        uint32_t numTowers = ctxt.getLevel() + 1;
        double modToDrop = static_cast<double>(cc.prime.at(numTowers - 1).p);

        double adjustmentFactor = (targetSF / sourceSF) * (modToDrop / sourceSF);
        double pow = std::pow((double)2.0, (double)-1.0 * (double)correction);
        adjustmentFactor *= pow;
        if constexpr (PRINT)
            std::cout << adjustmentFactor << std::endl;

        if (!prescaled) {
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());

            }
            ctxt.multScalar(adjustmentFactor);
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());

            }

            ctxt.rescaleInternal();
            ctxt.dropToLevel(0, true);
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
            }
        } else {
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Prescale path ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
            }
            if (ctxt.NoiseLevel == 2) {
                ctxt.dropToLevel(1, true);
                ctxt.rescaleInternal();
            } else {
                ctxt.dropToLevel(0, true);
            }
        }
        ctxt.NoiseFactor = targetSF;
    } else {

        if (!prescaled) {
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
            }
            ctxt.multScalar(std::pow((double)2.0, (double)-1.0 * (double)correction), false);
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
            }
            ctxt.rescaleInternal();
            ctxt.dropToLevel(0);
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Initial ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
            }
        } else {
            if constexpr (PRINT) {
                HIP_CHECK(hipDeviceSynchronize());
                std::cout << "Prescale path ";
                for (auto& j : ctxt.c0.GPU) {
                    HIP_CHECK(hipSetDevice(j.device));
                    for (auto& i : j.limb)
                        SWITCH(i, printThisLimb(1));
                }
                std::cout << std::endl;
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
            }
            if (ctxt.NoiseLevel == 2) {
                ctxt.dropToLevel(1);
                ctxt.rescaleInternal();
            } else {
                ctxt.dropToLevel(0);
            }
        }
    }

    if (sparse_encaps) {
        auto& sparse_context = cc.GetBootPrecomputation(slots).sparse_context;
        auto sparse_context_use = sparse_context.lock();
        Ciphertext sparse_ctxt(sparse_context_use);
        auto& atob = CKKS::GetSecretSwitchingKey(ctxt.cc_, sparse_context_use, ctxt.keyID);

        sparse_ctxt.reinterpretContext(ctxt);
        sparse_ctxt.keySwitchSparse(atob);
        ctxt.reinterpretContext(sparse_ctxt);
        ctxt.NoiseFactor = targetSF;
    }

    if constexpr (PRINT) {
        std::cout << "Adjustment 1: ";
        HipCheckErrorMod;
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }

    ctxt.c0.INTT(cc.batch, true);

    if constexpr (PRINT) {
        HipCheckErrorMod;
        std::cout << "Adjustment ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }

    ctxt.c0.grow(cc.L - (cc.rescaleTechnique == FLEXIBLEAUTOEXT));
    if (MODRAISE_WITH_P0) {
        ctxt.c0.generateSpecialLimbs(false, true);
        ctxt.c0.setLevel(cc.L + 1);
    }

    if constexpr (PRINT) {
        HipCheckErrorMod;
        std::cout << "Adjustment ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c0.broadcastLimb0();
    if constexpr (PRINT) {
        HipCheckErrorMod;
        std::cout << "Adjustment ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c0.NTT(cc.batch, true);

    if constexpr (PRINT) {
        std::cout << "ModRaise ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c1.INTT(cc.batch, true);
    if constexpr (PRINT) {
        std::cout << "Adjustment c1 ";
        for (auto& j : ctxt.c1.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }

    ctxt.c1.grow(cc.L - (cc.rescaleTechnique == FLEXIBLEAUTOEXT));
    if (MODRAISE_WITH_P0) {
        ctxt.c1.generateSpecialLimbs(false, true);
        ctxt.c1.setLevel(cc.L + 1);
    }

    if constexpr (PRINT) {
        std::cout << "Adjustment c1  ";
        for (auto& j : ctxt.c1.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c1.broadcastLimb0();
    if constexpr (PRINT) {
        std::cout << "Adjustment c1";
        for (auto& j : ctxt.c1.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }
    ctxt.c1.NTT(cc.batch, true);
    if constexpr (PRINT) {
        std::cout << "Adjustment c1";
        for (auto& j : ctxt.c1.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
    }

    if (sparse_encaps) {
        auto& sparse_context = cc.GetBootPrecomputation(slots).sparse_context;
        auto sparse_context_use = sparse_context.lock();
        auto& btoa = CKKS::GetSecretSwitchingKey(sparse_context_use, ctxt.cc_, ctxt.keyID);
        ctxt.keySwitch(btoa);
    }

    ctxt.slots = cc.N / 2;
}
