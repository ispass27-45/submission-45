#include "CKKS/ApproxModEval.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "CudaUtils.cuh"
#include "ElemenwiseBatchKernels.cuh"
#include <complex>
#include <iostream>
#include <cstring>
#include <stdexcept>
#include <type_traits>
#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;
#else
#include <source_location>
using sc = std::source_location;
#endif

constexpr bool PRINT = false;

using namespace FIDESlib::CKKS;

void evalChebyshevSeries(Ciphertext& ctxt, const KeySwitchingKey& keySwitchingKey, std::vector<double>& coefficients, double lower_bound, double upper_bound);
void applyDoubleAngleIterations(Ciphertext& ctxt, int its, const KeySwitchingKey& kskEval);

void FIDESlib::CKKS::approxModReduction(Ciphertext& ctxtEnc, Ciphertext& ctxtEncI, const KeySwitchingKey& keySwitchingKey, uint64_t post) {
    HipNvtxRange r(std::string{ sc::current().function_name() });

    if constexpr (PRINT)
        std::cout << "Approx mod red start " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;

    bool constexpr COMPLEX = true;
    ContextData& cc = ctxtEnc.cc;

    if constexpr (COMPLEX)
        evalChebyshevSeries(ctxtEncI, cc.GetCoeffsChebyshev(), -1.0, 1.0);
    evalChebyshevSeries(ctxtEnc, cc.GetCoeffsChebyshev(), -1.0, 1.0);
    if constexpr (PRINT) {
        std::cout << "ctxtEnc res " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;
        for (auto& i : ctxtEnc.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEnc.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;

        std::cout << "ctxtEncI res " << ctxtEncI.getLevel() << " " << ctxtEncI.NoiseLevel << std::endl;
        for (auto& i : ctxtEncI.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEncI.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
    }

    applyDoubleAngleIterations(ctxtEnc, cc.GetDoubleAngleIts(), keySwitchingKey);
    if constexpr (COMPLEX)
        applyDoubleAngleIterations(ctxtEncI, cc.GetDoubleAngleIts(), keySwitchingKey);
    if constexpr (PRINT) {
        std::cout << "ctxtEnc DA res " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;
        for (auto& i : ctxtEnc.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEnc.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;

        std::cout << "ctxtEncI DA res " << ctxtEncI.getLevel() << " " << ctxtEncI.NoiseLevel << std::endl;
        for (auto& i : ctxtEncI.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEncI.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
    }

    if constexpr (COMPLEX)
        ctxtEncI.multMonomial(cc.N / 2);

    if constexpr (COMPLEX)
        ctxtEnc.add(ctxtEncI);
    if constexpr (!COMPLEX)
        ctxtEnc.add(ctxtEnc);

    multIntScalar(ctxtEnc, post);

    if constexpr (PRINT) {
        std::cout << "ctxtEnc final res " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;
        for (auto& i : ctxtEnc.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEnc.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
    }
}

void FIDESlib::CKKS::approxModReductionSparse(Ciphertext& ctxtEnc, uint64_t post) {
    HipNvtxRange r(std::string{ sc::current().function_name() });
    ContextData& cc = ctxtEnc.cc;

    KeySwitchingKey& keySwitchingKey = cc.GetEvalKey(ctxtEnc.keyID);

    evalChebyshevSeries(ctxtEnc, cc.GetCoeffsChebyshev(), (double)-1.0, (double)1.0);

    if constexpr (PRINT) {
        std::cout << "ctxtEnc res " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;
        for (auto& i : ctxtEnc.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEnc.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
    }
    applyDoubleAngleIterations(ctxtEnc, cc.GetDoubleAngleIts(), keySwitchingKey);
    if constexpr (PRINT) {
        std::cout << "ctxtEnc DA " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;
        for (auto& i : ctxtEnc.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEnc.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
    }
    multIntScalar(ctxtEnc, post);
    if constexpr (PRINT) {
        std::cout << "ctxtEnc final " << ctxtEnc.getLevel() << " " << ctxtEnc.NoiseLevel << std::endl;
        for (auto& i : ctxtEnc.c0.GPU.at(0).limb) {
            HIP_CHECK(hipSetDevice(ctxtEnc.c0.GPU.at(0).device));
            SWITCH(i, printThisLimb(1));
        }
        std::cout << std::endl;
    }

}

void FIDESlib::CKKS::multIntScalar(Ciphertext& ctxt, uint64_t op) {
    HipNvtxRange r(std::string{ sc::current().function_name() });
    std::vector<uint64_t> op_(ctxt.getLevel() + 1, op);
    ctxt.c0.multScalar(op_);
    ctxt.c1.multScalar(op_);
}

namespace FIDESlib::CKKS {

enum PS_MODE { FULL, RECORD, REMAINING };

template <typename T>
struct PSRecordFused {
    std::vector<std::vector<T>> constants;
    std::vector<int> target_level;
    std::vector<Ciphertext> rev_result_ciphertexts;
};

template <typename Scalar>
void innerEvalChebyshevPS(const Ciphertext& x,
    Ciphertext& out,
    const std::vector<Scalar>& coefficients,
    const uint32_t k,
    uint32_t m,
    const std::vector<Ciphertext*>& T,
    const std::vector<Ciphertext*>& T2,
    int level_offset = 0,
    PS_MODE mode = FULL,
    PSRecordFused<Scalar>* psRecord = nullptr, const std::vector<Ciphertext*>&T2_norescale = {}) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    const FIDESlib::CKKS::Context& cc_ = x.cc_;

    uint32_t k2m2k = k * (1 << (m - 1)) - k;

    std::vector<Scalar> Tkm(k2m2k + k + 1);
    Tkm.back() = 1;
    auto divqr = lbcrypto::LongDivisionChebyshev(coefficients, Tkm);

    auto& r2 = divqr->r;
    if (uint32_t n = lbcrypto::Degree(r2); static_cast<int32_t>(k2m2k - n) <= 0) {
        r2.resize(n + 1);
        r2[k2m2k] -= 1;
    } else {
        r2.resize(k2m2k + 1);
        r2.back() = -1;
    }

    auto divcs = lbcrypto::LongDivisionChebyshev(r2, divqr->q);

    Ciphertext su_(cc_), qu_(cc_);
    std::unique_ptr<Ciphertext> su_tmp, qu_tmp;
    Ciphertext *su = nullptr, *qu = nullptr;
    Ciphertext& cu = out;

    if (lbcrypto::Degree(divqr->q) > k) {
        innerEvalChebyshevPS(x, qu_, divqr->q, k, m - 1, T, T2, level_offset, mode, psRecord, T2_norescale);
        if (mode != RECORD)
            qu_.rescale();
        qu = &qu_;
    } else {
        if (mode == RECORD) {
            auto copy = divqr->q;
            copy[0] /= 2.0;
            psRecord->constants.emplace_back(std::move(copy));
            psRecord->target_level.emplace_back((int)T2[m - 1]->getLevel() + (T2[m - 1]->NoiseLevel == 1) - level_offset);
        } else if (mode == REMAINING) {
            qu_tmp = std::make_unique<Ciphertext>(std::move(psRecord->rev_result_ciphertexts.back()));
            psRecord->rev_result_ciphertexts.pop_back();
            qu_tmp->rescale();
            qu = qu_tmp.get();
        } else {
            qu_.evalPartialLinearWSumWithBias(T, divqr->q, divqr->q.front() / 2.0, divqr->q.size() - 1, (int)T2[m - 1]->getLevel() + (T2[m - 1]->NoiseLevel == 1) - level_offset);
            qu = &qu_;
        }
    }

    auto& s2 = divcs->r;
    s2.resize(k2m2k + 1);
    s2.back() = 1;

    if (lbcrypto::Degree(s2) > k) {
        innerEvalChebyshevPS(x, su_, s2, k, m - 1, T, T2, level_offset + 1, mode, psRecord, T2_norescale);
        su = &su_;
    } else {
        if (mode == RECORD) {
            auto copy = s2;
            copy[0] /= 2.0;
            psRecord->constants.emplace_back(std::move(copy));
            psRecord->target_level.emplace_back((int)T2[m - 1]->getLevel() + (T2[m - 1]->NoiseLevel == 1) - level_offset - 1);
        } else if (mode == REMAINING) {
            su_tmp = std::make_unique<Ciphertext>(std::move(psRecord->rev_result_ciphertexts.back()));
            psRecord->rev_result_ciphertexts.pop_back();
            su = su_tmp.get();
        } else {
            su_.evalPartialLinearWSumWithBias(
                T, s2, s2.front() / 2.0, (uint32_t)s2.size() - 1, (int)T2[m - 1]->getLevel() + (T2[m - 1]->NoiseLevel == 1) - level_offset - 1, false);
            su = &su_;
        }
    }

    if (uint32_t n = lbcrypto::Degree(divcs->q); n >= 1) {
        if (mode == RECORD) {
            auto copy = divcs->q;
            copy[0] /= 2.0;
            psRecord->constants.emplace_back(std::move(copy));
            psRecord->target_level.emplace_back((int)T2[m - 1]->getLevel() + (T2[m - 1]->NoiseLevel == 1) - level_offset);
        } else if (mode == REMAINING) {
            if (psRecord->rev_result_ciphertexts.back().getLevel() == T2_norescale[m-1]->getLevel()) {
                cu.addMutable(psRecord->rev_result_ciphertexts.back(), (const Ciphertext&) *T2_norescale[m-1]);
                cu.rescale();
            } else {
                psRecord->rev_result_ciphertexts.back().rescale();
                cu.addMutable(psRecord->rev_result_ciphertexts.back(), (const Ciphertext&) *T2[m - 1]);
            }
            psRecord->rev_result_ciphertexts.pop_back();
        } else {
            cu.evalPartialLinearWSumWithBias(
                T, divcs->q, divcs->q.front() / 2.0, divcs->q.size() - 1, (int)T2[m - 1]->getLevel() + (T2[m - 1]->NoiseLevel == 1) - level_offset, false);
            if (cu.getLevel() == T2_norescale[m-1]->getLevel()) {
                cu.add(*T2_norescale[m -1]);
                cu.rescale();
            } else {
                cu.rescale();
                cu.add(*T2[m - 1]);
            }
        }
    } else {
        if (mode != RECORD)
            cu.addScalar(*T2[m - 1], divcs->q.front() / 2.0);
    }

    if (mode != RECORD) {
        cu.multMutable(*qu);
        cu.addMutable(*su);
    }
}

constexpr bool SEQUENTIAL_PS = false;

template <typename Scalar>
static std::vector<Ciphertext> evalChebyPolysLinear(Ciphertext& x, const std::vector<Scalar>& coefficients,
                                                    double a, double b) {
    const uint32_t k = static_cast<uint32_t>(coefficients.size()) - 1;
    auto cc = x.cc_;
    std::vector<Ciphertext> T;
    T.reserve(k);
    T.emplace_back(cc);

    if (!lbcrypto::IsNotEqualNegOne(a) && !lbcrypto::IsNotEqualOne(b)) {
        T[0].copy(x);
    } else {
        const double alpha = 2 / (b - a);
        const double beta = a * alpha;
        T[0].multScalar(x, alpha);
        T[0].rescale();
        if (lbcrypto::IsNotEqualZero(-1.0 - beta))
            T[0].addScalar(-1.0 - beta);
    }

    for (uint32_t i = 2; i <= k; ++i) {
        T.emplace_back(cc);
        if (i & 0x1) {

            T[i - 1].mult(T[i / 2 - 1], T[i / 2]);
            T[i - 1].add(T[i - 1]);
            T[i - 1].rescale();
            T[i - 1].sub(T[0]);
        } else {

            T[i - 1].square(T[i / 2 - 1]);
            T[i - 1].add(T[i - 1]);
            T[i - 1].rescale();
            T[i - 1].addScalar(-1.0);
        }
    }

    if (x.cc.rescaleTechnique == FIXEDMANUAL) {
        const int target = T[k - 1].getLevel();
        for (uint32_t i = 1; i < k; ++i)
            if (T[i - 1].getLevel() > target)
                T[i - 1].dropToLevel(target,  true);
    }
    return T;
}

template <typename Scalar>
static void evalChebyshevSeriesLinear(Ciphertext& ctxt, const std::vector<Scalar>& coefficients, double a, double b) {
    std::vector<Ciphertext> T = evalChebyPolysLinear(ctxt, coefficients, a, b);
    const uint32_t k = static_cast<uint32_t>(coefficients.size()) - 2;
    auto cc = ctxt.cc_;

    Ciphertext result(cc);
    result.multScalar(T[k], coefficients[k + 1]);

    for (uint32_t i = 0; i < k; ++i) {
        if (lbcrypto::IsNotEqualZero(coefficients[i + 1])) {
            Ciphertext term(cc);
            term.multScalar(T[i], coefficients[i + 1]);
            result.add(term);
        }
    }

    result.rescale();

    result.addScalar(coefficients[0] / 2.0);
    ctxt.copy(result);
}

template <typename Scalar>
void evalChebyshevSeries(Ciphertext& ctxt, std::vector<Scalar>& coefficients, double lower_bound, double upper_bound) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });

    auto degree = lbcrypto::Degree(coefficients);

    if (degree < 5) {
        evalChebyshevSeriesLinear(ctxt, coefficients, lower_bound, upper_bound);
        return;
    }
    auto degs = lbcrypto::ComputeDegreesPS(degree);
    uint32_t k = degs[0];
    uint32_t m = degs[1];

    Ciphertext& x = ctxt;

    double& a = lower_bound;
    double& b = upper_bound;
    auto cc = ctxt.cc_;
    std::vector<Ciphertext> T, T_norescale;
    T.emplace_back(cc);
    if (cc->rescaleTechnique == FIXEDMANUAL)
        T_norescale.emplace_back(cc);
    T[0].copy(x);
    if (lbcrypto::IsNotEqualNegOne(a) || lbcrypto::IsNotEqualOne(b)) {

        double alpha = 2 / (b - a);
        double beta = a * alpha;

        if (lbcrypto::IsNotEqualOne(alpha)) {
            if (x.NoiseLevel == 2) {
                x.rescaleInternal();
            }
            T[0].multScalar(x, alpha);
        }
        if (lbcrypto::IsNotEqualZero(-1.0 - beta))
            T[0].addScalar(-1.0 - beta);

        if (cc->rescaleTechnique == FIXEDMANUAL)
            T_norescale[0].copy(T[0]);
        if (T[0].NoiseLevel == 2) {
            T[0].rescaleInternal();
        }

    } else {
        if (cc->rescaleTechnique == FIXEDMANUAL)
            T_norescale[0].copy(T[0]);

        if (T[0].NoiseLevel == 2) {
            T[0].rescaleInternal();
        }
    }
    if (cc->rescaleTechnique == FIXEDMANUAL) {
        if (T_norescale[0].NoiseLevel == 1) {
            T_norescale[0].multScalar(1.0);
        }
    }

    assert(T[0].NoiseLevel == 1);
    if (cc->rescaleTechnique == FIXEDMANUAL) assert(T_norescale[0].NoiseLevel == 2);

    for (uint32_t i = 2; i <= k; ++i) {
        T.emplace_back(cc);
        if (i & 0x1) {

            T[i - 1].mult(T[i / 2 - 1], T[i / 2]);
            T[i - 1].add(T[i - 1]);
            if (cc->rescaleTechnique == FIXEDMANUAL) {
                T[i - 1].sub(T_norescale[0]);
            } else {
                T[i - 1].sub(T[0]);
            }
            T[i - 1].rescaleInternal();
        } else {

            T[i - 1].square(T[i / 2 - 1]);

            T[i - 1].add(T[i - 1]);
            T[i - 1].addScalar(-1.0);
            T[i - 1].rescaleInternal();
        }
    }
    std::vector<Ciphertext> T2, T2_norescale;

    T2.emplace_back(cc);
    T2_norescale.emplace_back(cc);

    Ciphertext T2km1(cc);
    T2km1.copy(T.back());

    for (uint32_t i = 1; i < m; ++i) {
        T2.emplace_back(cc);
        T2_norescale.emplace_back(cc);

        T2[i].square(i - 1 == 0 ? T.back() : T2[i - 1]);
        T2[i].add(T2[i]);
        T2[i].addScalar(-1.0);
        T2_norescale[i].copy(T2[i]);
        T2[i].rescale();
        if (T2[i].NoiseLevel == 2)
            T2[i].rescaleInternal();

        T2km1.mult(T2[i]);
        T2km1.add(T2km1);
        T2km1.rescale();
        T2km1.sub(T.back());
    }

    std::vector<Ciphertext*> T_ptr, T2_ptr, T2_ptr_norescale;
    for (auto& i : T)
        T_ptr.push_back(&i);
    for (auto& i : T2)
        T2_ptr.push_back(&i);
    for (auto& i : T2_norescale)
        T2_ptr_norescale.push_back(&i);

    uint32_t k2m2k = k * (1 << (m - 1)) - k;

    auto f2 = coefficients;
    f2.resize(lbcrypto::Degree(f2) + 1);
    f2.resize(2 * k2m2k + k + 1);
    f2.back() = 1;

    if (SEQUENTIAL_PS) {
        PSRecordFused<Scalar>* noRecord = nullptr;
        innerEvalChebyshevPS(T[0], ctxt, f2, k, m, T_ptr, T2_ptr, 0, FULL, noRecord, T2_ptr_norescale);
    } else {

        PSRecordFused<Scalar> record;
        innerEvalChebyshevPS(T[0], ctxt, f2, k, m, T_ptr, T2_ptr, 0, RECORD, &record, T2_ptr_norescale);
        std::vector<Ciphertext> ws;
        ws.reserve(record.constants.size());
        ws = Ciphertext::evalMultiplePartialLinearWSumWithBias(T_ptr, record.constants, record.target_level,
                                                                false);
        record.rev_result_ciphertexts.reserve(ws.size());
        for (size_t i = 0; i < ws.size(); ++i)
            record.rev_result_ciphertexts.emplace_back(std::move(ws[ws.size() - 1 - i]));
        innerEvalChebyshevPS(T[0], ctxt, f2, k, m, T_ptr, T2_ptr, 0, REMAINING, &record, T2_ptr_norescale);
    }
    ctxt.rescale();
    ctxt.subMutable(T2km1);
}

static inline uint32_t msbOf(uint64_t v) {
    return 64 - __builtin_clzll(v);
}

template <typename T>
SeriesPowers evalPowersLinear(Ciphertext& x, const std::vector<T>& coefficients, bool fused = false) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    const uint32_t k = static_cast<uint32_t>(coefficients.size()) - 1;
    std::vector<bool> indices(k, false);

    for (uint32_t i = k; i > 0; --i) {
        if (0 == (i & (i - 1))) {

            indices[i - 1] = true;
        } else {

            if (lbcrypto::IsNotEqualZero(coefficients[i])) {
                uint32_t rem = i;

                while (0 != (rem & (rem - 1))) {
                    indices[rem - 1] = true;
                    rem &= (uint64_t(1) << (msbOf(rem) - 1)) - 1;
                }
            }
        }
    }

    constexpr uint32_t compositeDegree = 1;

    SeriesPowers sp(x.cc_);
    sp.powers.reserve(k);
    for (uint32_t i = 0; i < k; ++i)
        sp.powers.emplace_back(x.cc_);
    sp.powers[0].copy(x);

    for (uint32_t i = 2; i <= k; ++i) {
        if (0 == (i & (i - 1))) {
            sp.powers[i - 1].square(sp.powers[i / 2 - 1]);

            fused ? sp.powers[i - 1].rescaleInternal() : sp.powers[i - 1].rescale();
        } else if (indices[i - 1]) {
            uint64_t p = (uint64_t(1) << (msbOf(i) - 1)) - 1;
            uint64_t r = (i & p) - 1;
            uint32_t diff = sp.powers[r].getLevel() - sp.powers[p].getLevel();

            if (x.cc.rescaleTechnique == FIXEDMANUAL)
                sp.powers[r].dropToLevel(sp.powers[r].getLevel() - diff / compositeDegree);
            sp.powers[i - 1].mult(sp.powers[p], sp.powers[r]);
            fused ? sp.powers[i - 1].rescaleInternal() : sp.powers[i - 1].rescale();
        }
    }

    if (!fused) {
        for (uint32_t i = 1; i < k; ++i) {
            if (indices[i - 1]) {
                uint32_t diff = sp.powers[i - 1].getLevel() - sp.powers[k - 1].getLevel();
                if (x.cc.rescaleTechnique == FIXEDMANUAL)
                    sp.powers[i - 1].dropToLevel(sp.powers[i - 1].getLevel() - diff / compositeDegree);
            }
        }
    }
    return sp;
}

template <typename T>
SeriesPowers evalPowersPS(Ciphertext& x, uint32_t degree, bool fused = false) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    auto degs = lbcrypto::ComputeDegreesPS(degree);
    const uint32_t k = degs[0];
    const uint32_t m = degs[1];

    constexpr uint32_t compositeDegree = 1;

    SeriesPowers sp(x.cc_);
    sp.k = k;
    sp.m = m;
    sp.powers.reserve(k);
    for (uint32_t i = 0; i < k; ++i)
        sp.powers.emplace_back(x.cc_);
    sp.powers[0].copy(x);

    uint32_t powerOf2 = 2;
    uint32_t rem = 0;
    for (uint32_t i = 2; i <= k; ++i) {
        if (rem == 0) {
            sp.powers[i - 1].square(sp.powers[(powerOf2 >> 1) - 1]);
        } else {
            uint32_t diff = sp.powers[rem - 1].getLevel() - sp.powers[powerOf2 - 1].getLevel();

            if (x.cc.rescaleTechnique == FIXEDMANUAL)
                sp.powers[rem - 1].dropToLevel(sp.powers[rem - 1].getLevel() - diff / compositeDegree);
            if (!fused)
                sp.powers[i - 1].mult(sp.powers[powerOf2 - 1], sp.powers[rem - 1]);
            else {
                if (i & 1 == 0) {
                    sp.powers[i - 1].square(sp.powers[i/2 - 1]);
                } else {
                    sp.powers[i - 1].mult(sp.powers[i/2 - 1], sp.powers[i/2 - 1 + (i&1)]);
                }
            }
        }

        if (++rem == powerOf2) {
            powerOf2 <<= 1;
            rem = 0;
        }

        fused ? sp.powers[i - 1].rescaleInternal() : sp.powers[i - 1].rescale();
    }

    if (!fused) {
        uint32_t levelk = sp.powers[k - 1].getLevel();
        if (x.cc.rescaleTechnique == FIXEDMANUAL) {
            for (uint32_t i = 1; i < k; ++i)
                sp.powers[i - 1].dropToLevel(levelk);
        } else {

            for (uint32_t i = 1; i < k; ++i) {
                const Ciphertext& c2 = sp.powers[k - 1];
                sp.powers[i - 1].adjustScaleAndLevel(c2.NoiseLevel, c2.getLevel(), c2.NoiseFactor);
            }
        }
    }

    sp.powers2.reserve(m);
    sp.powers2_norescale.reserve(m);
    for (uint32_t i = 0; i < m; ++i) {
        sp.powers2.emplace_back(x.cc_);
        sp.powers2_norescale.emplace_back(x.cc_);
    }

    sp.power2km1.copy(sp.powers[k - 1]);

    for (uint32_t i = 1; i < m; ++i) {
        sp.powers2[i].square(i == 1 ? sp.powers.back() : sp.powers2[i - 1]);

        if (fused) {
            sp.powers2_norescale[i].copy(sp.powers2[i]);
            if (sp.powers2[i].NoiseLevel == 2)
                sp.powers2[i].rescaleInternal();
        } else {
            sp.powers2[i].rescale();
        }

        sp.power2km1.mult(sp.powers2[i]);
        sp.power2km1.rescale();
    }
    return sp;
}

template <typename T>
SeriesPowers evalPowers(Ciphertext& ctxt, const std::vector<T>& coefficients, bool fused) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    uint32_t d = lbcrypto::Degree(coefficients);
    if (d < 5)
        return evalPowersLinear<T>(ctxt, coefficients, fused);
    return evalPowersPS<T>(ctxt, d, fused);
}

template <typename T>
void evalPartialLinearWSum(Ciphertext& out, const std::vector<Ciphertext>& ctxs, const std::vector<T>& weights,
                           uint32_t limit) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    ContextData& cc = ctxs[0].cc;
    if (cc.rescaleTechnique == FIXEDMANUAL) {
        out.multScalar(ctxs[0], weights[1]);
        for (uint32_t i = 1; i < limit; ++i) {
            Ciphertext term(ctxs[0].cc_);
            term.copy(ctxs[i]);
            term.multScalar(weights[i + 1]);
            out.add(term);
        }
        out.rescale();
    } else {

        uint32_t maxLevel = ctxs[0].getLevel();
        uint32_t maxIdx = 0;
        for (uint32_t i = 1; i < limit; ++i) {
            if ((ctxs[i].getLevel() > maxLevel) ||
                ((ctxs[i].getLevel() == maxLevel) && (ctxs[i].NoiseLevel == 2))) {
                maxLevel = ctxs[i].getLevel();
                maxIdx = i;
            }
        }
        const Ciphertext& ctm = ctxs[maxIdx];
        const bool reduceAll = (ctm.NoiseLevel == 2);
        for (uint32_t i = 0; i < limit; ++i) {
            Ciphertext term(ctxs[0].cc_);
            term.copy(ctxs[i]);

            if (term.getLevel() > ctm.getLevel()) {
                term.adjustScaleAndLevel(ctm.NoiseLevel, ctm.getLevel(), ctm.NoiseFactor);
            } else if (term.getLevel() < ctm.getLevel()) {
                assert(false);
            }
            if (reduceAll)
                term.rescaleInternal();
            term.multScalar(weights[i + 1]);
            if (i == 0)
                out.copy(term);
            else
                out.add(term);
        }

    }
}

template <typename T>
void innerEvalPolyPS(const Ciphertext& x,
    Ciphertext& out,
    const std::vector<T>& coefficients,
    const uint32_t k,
    uint32_t m,
    const std::vector<Ciphertext>& powers,
    const std::vector<Ciphertext>& powers2) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    FIDESlib::CKKS::Context cc_ = x.cc_;

    uint32_t k2m2k = k * (1 << (m - 1)) - k;

    std::vector<T> xkm(k2m2k + k + 1);
    xkm.back() = 1;
    auto divqr = lbcrypto::LongDivisionPoly(coefficients, xkm);

    auto& r2 = divqr->r;
    if (uint32_t n = lbcrypto::Degree(r2); static_cast<int32_t>(k2m2k - n) <= 0) {
        r2.resize(n + 1);
        r2[k2m2k] -= 1;
    } else {
        r2.resize(k2m2k + 1);
        r2.back() = -1;
    }

    auto divcs = lbcrypto::LongDivisionPoly(r2, divqr->q);

    Ciphertext qu(cc_), su(cc_), cu(cc_);

    if (lbcrypto::Degree(divqr->q) > k) {
        innerEvalPolyPS<T>(x, qu, divqr->q, k, m - 1, powers, powers2);
    } else {
        qu.copy(powers[k - 1]);
        qu.addScalar(divqr->q.front());
        divqr->q.resize(k);
        if (uint32_t n = lbcrypto::Degree(divqr->q); n > 0) {
            Ciphertext tmp(cc_);
            evalPartialLinearWSum<T>(tmp, powers, divqr->q, n);
            qu.add(tmp);
        }
    }

    auto& s2 = divcs->r;
    s2.resize(k2m2k + 1);
    s2.back() = 1;
    if (lbcrypto::Degree(s2) > k) {
        innerEvalPolyPS<T>(x, su, s2, k, m - 1, powers, powers2);
    } else {
        su.copy(powers[k - 1]);
        su.addScalar(s2.front());
        s2.resize(k);
        if (uint32_t n = lbcrypto::Degree(s2); n > 0) {
            Ciphertext tmp(cc_);
            evalPartialLinearWSum<T>(tmp, powers, s2, n);
            su.add(tmp);
        }
    }

    if (uint32_t n = lbcrypto::Degree(divcs->q); n == 0) {
        cu.copy(powers2[m - 1]);
        cu.addScalar(divcs->q.front());
    } else if (n == 1) {
        if (lbcrypto::IsNotEqualOne(divcs->q[1])) {
            cu.multScalar(powers.front(), divcs->q[1]);
            cu.rescale();
            cu.add(powers2[m - 1]);
        } else {
            cu.copy(powers2[m - 1]);
            cu.add(powers.front());
        }
        cu.addScalar(divcs->q.front());
    } else {
        Ciphertext tmp(cc_);
        evalPartialLinearWSum<T>(tmp, powers, divcs->q, n);
        cu.copy(powers2[m - 1]);
        cu.add(tmp);
        cu.addScalar(divcs->q.front());
    }

    out.mult(cu, qu);
    out.rescale();
    out.add(su);
}

template <typename T>
Ciphertext evalPolyLinearWithPrecomp(const std::vector<Ciphertext>& powers, const std::vector<T>& coefficients) {
    if (coefficients.size() < 2)
        throw std::invalid_argument("The coefficients vector should contain at least 2 elements");
    const uint32_t k = static_cast<uint32_t>(coefficients.size()) - 1;
    if (!lbcrypto::IsNotEqualZero(coefficients[k]))
        throw std::invalid_argument("The highest-order coefficient cannot be set to 0");

    FIDESlib::CKKS::Context cc_ = powers[0].cc_;
    Ciphertext result(cc_);

    result.multScalar(powers[k - 1], coefficients[k]);

    for (uint32_t i = 1; i < k; ++i) {
        if (lbcrypto::IsNotEqualZero(coefficients[i])) {
            Ciphertext tmp(cc_);
            tmp.copy(powers[i - 1]);
            tmp.multScalar(coefficients[i]);
            result.add(tmp);
        }
    }

    result.rescale();

    result.addScalar(coefficients[0]);

    return result;
}

template <typename T>
Ciphertext evalPolyPSWithPrecomp(const SeriesPowers& sp, const std::vector<T>& coefficients) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    const auto& powers = sp.powers;
    const auto& powers2 = sp.powers2;
    const Ciphertext& power2km1 = sp.power2km1;
    const uint32_t k = sp.k;
    const uint32_t m = sp.m;
    FIDESlib::CKKS::Context cc_ = sp.cc_;

    const uint32_t k2m2k = k * (1 << (m - 1)) - k;
    auto f2 = coefficients;
    f2.resize(lbcrypto::Degree(f2) + 1);
    f2.resize(2 * k2m2k + k + 1);
    f2.back() = 1;

    Ciphertext result(cc_);
    innerEvalPolyPS<T>(powers[0], result, f2, k, m, powers, powers2);
    result.sub(power2km1);
    return result;
}

enum PS_FUSED_MODE { FUSED_FULL, FUSED_RECORD, FUSED_REMAINING };

template <typename T>
void innerEvalPolyPSFused(Ciphertext& out,
    const std::vector<Ciphertext*>& powers,
    const std::vector<Ciphertext>& powers2,
    const std::vector<T>& coefficients,
    const uint32_t k,
    uint32_t m,
    int level_offset = 0,
    PS_FUSED_MODE mode = FUSED_FULL,
    PSRecordFused<T>* record = nullptr,const std::vector<Ciphertext>&powers2_norescale = {}) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    FIDESlib::CKKS::Context cc_ = out.cc_;

    if (out.keyID.empty() && !powers.empty())
        out.keyID = powers.front()->keyID;

    uint32_t k2m2k = k * (1 << (m - 1)) - k;

    std::vector<T> xkm(k2m2k + k + 1);
    xkm.back() = 1;
    auto divqr = lbcrypto::LongDivisionPoly(coefficients, xkm);

    auto& r2 = divqr->r;
    if (uint32_t n = lbcrypto::Degree(r2); static_cast<int32_t>(k2m2k - n) <= 0) {
        r2.resize(n + 1);
        r2[k2m2k] -= 1;
    } else {
        r2.resize(k2m2k + 1);
        r2.back() = -1;
    }

    auto divcs = lbcrypto::LongDivisionPoly(r2, divqr->q);

    Ciphertext qu_(cc_), su_(cc_);
    qu_.keyID = su_.keyID = out.keyID;
    std::unique_ptr<Ciphertext> qu_tmp, su_tmp;
    Ciphertext* qu = nullptr;
    Ciphertext* su = nullptr;
    Ciphertext& cu = out;
    const int targetBase = powers2[m - 1].getLevel() + (powers2[m - 1].NoiseLevel == 1 ? 1 : 0);

    auto popRaw = [&]() -> std::unique_ptr<Ciphertext> {
        auto r = std::make_unique<Ciphertext>(std::move(record->rev_result_ciphertexts.back()));
        record->rev_result_ciphertexts.pop_back();
        return r;
    };

    if (lbcrypto::Degree(divqr->q) > k) {
        innerEvalPolyPSFused<T>(qu_, powers, powers2, divqr->q, k, m - 1, level_offset, mode, record, powers2_norescale);

        if (mode != FUSED_RECORD)
            qu_.rescale();
    } else {
        auto v = divqr->q;
        v.resize(k + 1);
        v[k] = (T)1;
        if (mode == FUSED_RECORD) {
            record->constants.emplace_back(std::move(v));
            record->target_level.emplace_back(targetBase - level_offset);
        } else if (mode == FUSED_REMAINING) {
            qu_tmp = popRaw();
            qu_tmp->rescale();
            qu = qu_tmp.get();
        } else {
            qu_.evalPartialLinearWSumWithBias(powers, v, v.front(), static_cast<int>(k), targetBase - level_offset,
                                               1);
            qu = &qu_;
        }
    }
    if (qu == nullptr)
        qu = &qu_;

    auto& s2 = divcs->r;
    s2.resize(k2m2k + 1);
    s2.back() = 1;
    if (lbcrypto::Degree(s2) > k) {
        innerEvalPolyPSFused<T>(su_, powers, powers2, s2, k, m - 1, level_offset + 1, mode, record, powers2_norescale);
    } else {
        auto v = s2;
        v.resize(k + 1);
        v[k] = (T)1;
        if (mode == FUSED_RECORD) {
            record->constants.emplace_back(std::move(v));
            record->target_level.emplace_back(targetBase - level_offset - 1);
        } else if (mode == FUSED_REMAINING) {
            su_tmp = popRaw();
            su = su_tmp.get();
        } else {
            su_.evalPartialLinearWSumWithBias(powers, v, v.front(), static_cast<int>(k),
                                              targetBase - level_offset - 1,  0);
            su = &su_;
        }
    }
    if (su == nullptr)
        su = &su_;

    if (uint32_t n = lbcrypto::Degree(divcs->q); n == 0) {
        cu.copy(powers2[m - 1]);
        cu.addScalar(divcs->q.front());
    } else {
        if (mode == FUSED_RECORD) {
            record->constants.emplace_back(divcs->q);
            record->target_level.emplace_back(targetBase - level_offset);
        } else if (mode == FUSED_REMAINING) {

            auto w = popRaw();
            if (w->getLevel() == powers2_norescale[m - 1].getLevel()) {
                cu.copy(*w);
                cu.add(powers2_norescale[m - 1]);
                cu.rescale();
            } else {
                w->rescale();
                cu.copy(*w);
                cu.add(powers2[m - 1]);
            }
        } else {
            cu.evalPartialLinearWSumWithBias(powers, divcs->q, divcs->q.front(), static_cast<int>(n),
                                             targetBase - level_offset,  0);
            if (cu.getLevel() == powers2_norescale[m - 1].getLevel()) {
                cu.add(powers2_norescale[m - 1]);
                cu.rescale();
            } else {
                cu.rescale();
                cu.add(powers2[m - 1]);
            }
        }
    }

    if (mode == FUSED_RECORD)
        return;

    out.multMutable(*qu);
    out.addMutable(*su);
}

template <typename T>
Ciphertext evalPolyPSWithPrecompFused(SeriesPowers& sp, const std::vector<T>& coefficients) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    const uint32_t k = sp.k;
    const uint32_t m = sp.m;
    FIDESlib::CKKS::Context cc_ = sp.cc_;

    const uint32_t k2m2k = k * (1 << (m - 1)) - k;

    auto f2 = coefficients;
    f2.resize(lbcrypto::Degree(f2) + 1);
    f2.resize(2 * k2m2k + k + 1);
    f2.back() = 1;

    std::vector<Ciphertext*> powers_ptrs;
    powers_ptrs.reserve(sp.powers.size());
    for (auto& p : sp.powers)
        powers_ptrs.push_back(&p);

    Ciphertext result(cc_);

    {
        PSRecordFused<T> record;
        innerEvalPolyPSFused<T>(result, powers_ptrs, sp.powers2, f2, k, m, 0, FUSED_RECORD, &record, sp.powers2_norescale);
        std::vector<Ciphertext> ws;
        ws.reserve(record.constants.size());

        ws = Ciphertext::evalMultiplePartialLinearWSumWithBias(powers_ptrs, record.constants, record.target_level,
                                                                false);

        record.rev_result_ciphertexts.reserve(ws.size());
        for (size_t i = 0; i < ws.size(); ++i)
            record.rev_result_ciphertexts.emplace_back(std::move(ws[ws.size() - 1 - i]));
        innerEvalPolyPSFused<T>(result, powers_ptrs, sp.powers2, f2, k, m, 0, FUSED_REMAINING, &record, sp.powers2_norescale);
    }

    result.rescale();
    result.sub(sp.power2km1);
    return result;
}

template <typename T>
Ciphertext evalPolyWithPrecomp(SeriesPowers& sp, const std::vector<T>& coefficients, bool fused) {
    FIDESlib::HipNvtxRange r(std::string{ sc::current().function_name() });
    uint32_t d = lbcrypto::Degree(coefficients);
    if (d < 5) {

        (void)fused;
        return evalPolyLinearWithPrecomp<T>(sp.powers, coefficients);
    }
    if (!fused)
        return evalPolyPSWithPrecomp<T>(sp, coefficients);
    return evalPolyPSWithPrecompFused<T>(sp, coefficients);
}

}

template void FIDESlib::CKKS::innerEvalChebyshevPS<double>(
    const FIDESlib::CKKS::Ciphertext&, FIDESlib::CKKS::Ciphertext&, const std::vector<double>&, const uint32_t, uint32_t,
    const std::vector<FIDESlib::CKKS::Ciphertext*>&, const std::vector<FIDESlib::CKKS::Ciphertext*>&, int,
    FIDESlib::CKKS::PS_MODE, FIDESlib::CKKS::PSRecordFused<double>*,const std::vector<Ciphertext*>&T2_norescale);
template void FIDESlib::CKKS::innerEvalChebyshevPS<std::complex<double>>(
    const FIDESlib::CKKS::Ciphertext&, FIDESlib::CKKS::Ciphertext&, const std::vector<std::complex<double>>&,
    const uint32_t, uint32_t, const std::vector<FIDESlib::CKKS::Ciphertext*>&,
    const std::vector<FIDESlib::CKKS::Ciphertext*>&, int, FIDESlib::CKKS::PS_MODE,
    FIDESlib::CKKS::PSRecordFused<std::complex<double>>*,const std::vector<Ciphertext*>&T2_norescale);
template void FIDESlib::CKKS::evalChebyshevSeries<double>(FIDESlib::CKKS::Ciphertext&, std::vector<double>&, double, double);
template void FIDESlib::CKKS::evalChebyshevSeries<std::complex<double>>(FIDESlib::CKKS::Ciphertext&, std::vector<std::complex<double>>&, double, double);
template FIDESlib::CKKS::SeriesPowers FIDESlib::CKKS::evalPowers<double>(FIDESlib::CKKS::Ciphertext&, const std::vector<double>&, bool);
template FIDESlib::CKKS::SeriesPowers FIDESlib::CKKS::evalPowers<std::complex<double>>(FIDESlib::CKKS::Ciphertext&, const std::vector<std::complex<double>>&, bool);
template void FIDESlib::CKKS::evalPartialLinearWSum<double>(FIDESlib::CKKS::Ciphertext&, const std::vector<FIDESlib::CKKS::Ciphertext>&, const std::vector<double>&, uint32_t);
template void FIDESlib::CKKS::evalPartialLinearWSum<std::complex<double>>(FIDESlib::CKKS::Ciphertext&, const std::vector<FIDESlib::CKKS::Ciphertext>&, const std::vector<std::complex<double>>&, uint32_t);
template void FIDESlib::CKKS::innerEvalPolyPS<double>(const FIDESlib::CKKS::Ciphertext&, FIDESlib::CKKS::Ciphertext&, const std::vector<double>&, const uint32_t, uint32_t, const std::vector<FIDESlib::CKKS::Ciphertext>&, const std::vector<FIDESlib::CKKS::Ciphertext>&);
template void FIDESlib::CKKS::innerEvalPolyPS<std::complex<double>>(const FIDESlib::CKKS::Ciphertext&, FIDESlib::CKKS::Ciphertext&, const std::vector<std::complex<double>>&, const uint32_t, uint32_t, const std::vector<FIDESlib::CKKS::Ciphertext>&, const std::vector<FIDESlib::CKKS::Ciphertext>&);
template FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::evalPolyLinearWithPrecomp<double>(const std::vector<FIDESlib::CKKS::Ciphertext>&, const std::vector<double>&);
template FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::evalPolyLinearWithPrecomp<std::complex<double>>(const std::vector<FIDESlib::CKKS::Ciphertext>&, const std::vector<std::complex<double>>&);
template FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::evalPolyPSWithPrecomp<double>(const FIDESlib::CKKS::SeriesPowers&, const std::vector<double>&);
template FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::evalPolyPSWithPrecomp<std::complex<double>>(const FIDESlib::CKKS::SeriesPowers&, const std::vector<std::complex<double>>&);
template FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::evalPolyWithPrecomp<double>(FIDESlib::CKKS::SeriesPowers&, const std::vector<double>&, bool);
template FIDESlib::CKKS::Ciphertext FIDESlib::CKKS::evalPolyWithPrecomp<std::complex<double>>(FIDESlib::CKKS::SeriesPowers&, const std::vector<std::complex<double>>&, bool);

void applyDoubleAngleIterations(Ciphertext& ctxt, int its, const KeySwitchingKey& kskEval) {
    FIDESlib::HipNvtxRange r_(std::string{ sc::current().function_name() });
    ContextData& cc = ctxt.cc;
    int32_t r = its;

    for (int32_t j = 1; j < r + 1; j++) {
        ctxt.square(false);
        ctxt.add(ctxt);
        double scalar = -std::pow(2.0 * M_PI, -std::pow(2.0, j - r));
        ctxt.addScalar(scalar);
        if (cc.rescaleTechnique == FIDESlib::CKKS::FIXEDMANUAL)
            ctxt.rescaleInternal();
    }
}
