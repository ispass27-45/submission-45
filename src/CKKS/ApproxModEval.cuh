#ifndef GPUCKKS_APPROXMODEVAL_CUH
#define GPUCKKS_APPROXMODEVAL_CUH

#include "CKKS/Ciphertext.cuh"
#include "CKKS/forwardDefs.cuh"
#include <cinttypes>
#include <vector>

namespace FIDESlib::CKKS {

struct SeriesPowers {
    Context cc_;
    std::vector<Ciphertext> powers;
    std::vector<Ciphertext> powers2;
    std::vector<Ciphertext> powers2_norescale;
    Ciphertext power2km1;
    uint32_t k = 0;
    uint32_t m = 0;

    explicit SeriesPowers(const Context& cc) : cc_(cc), power2km1(cc) {}
};

template <typename T>
SeriesPowers evalPowers(Ciphertext& ctxt, const std::vector<T>& coefficients, bool fused = false);

template <typename T>
void evalPartialLinearWSum(Ciphertext& out, const std::vector<Ciphertext>& ctxs, const std::vector<T>& weights,
                           uint32_t limit);

template <typename T>
void innerEvalPolyPS(const Ciphertext& x, Ciphertext& out, const std::vector<T>& coefficients, uint32_t k, uint32_t m,
                     const std::vector<Ciphertext>& powers, const std::vector<Ciphertext>& powers2);

template <typename T>
Ciphertext evalPolyLinearWithPrecomp(const std::vector<Ciphertext>& powers, const std::vector<T>& coefficients);

template <typename T>
Ciphertext evalPolyPSWithPrecomp(const SeriesPowers& sp, const std::vector<T>& coefficients);

template <typename T>
Ciphertext evalPolyWithPrecomp(SeriesPowers& sp, const std::vector<T>& coefficients, bool fused = false);

template <typename T>
void evalChebyshevSeries(Ciphertext& ctxt, std::vector<T>& coefficients, double lower_bound = -1.0, double upper_bound = 1.0);

void approxModReduction(Ciphertext& ctxtEnc, Ciphertext& ctxtEncI, const KeySwitchingKey& keySwitchingKey, uint64_t post);

void multIntScalar(Ciphertext& ctxt, uint64_t op);

void approxModReductionSparse(Ciphertext& ctxtEnc, uint64_t post);
}

#endif
