#ifndef FIDESLIB_MODMULT_CUH
#define FIDESLIB_MODMULT_CUH

#include "CKKS/forwardDefs.cuh"
#include "ConstantsGPU.cuh"
#include <cassert>
#include <cinttypes>

namespace FIDESlib {

template <typename T, ALGO algo = DEFAULT_ALGO> __global__ void mult_(T* a, const T* b, const int primeid, const __grid_constant__ int elem_b);

template <typename T, ALGO algo = DEFAULT_ALGO> __global__ void mult_(T* a, const T* b, const T* c, const int primeid, const __grid_constant__ int elem_c);

template <typename T, ALGO algo = DEFAULT_ALGO> __global__ void scalar_mult_(T* a, const T b, const int primeid, const T shoup_mu = 0);

template <ALGO algo = DEFAULT_ALGO>
__forceinline__ __device__ uint32_t modmult(const uint32_t a, const uint32_t b, const int primeid, const uint32_t shoup_b = 0);

template <ALGO algo = DEFAULT_ALGO>
__forceinline__ __device__ uint64_t modmult(const uint64_t a, const uint64_t b, const int primeid, const uint64_t shoup_b = 0);

__forceinline__ __device__ uint64_t Neal_mult_64(const uint64_t op1, const uint64_t op2, const uint64_t mu, const uint64_t prime, const uint32_t qbit) {

    __uint128_t c = (__uint128_t)op1 * op2;
    uint64_t rx = c >> (qbit - 2);
    uint64_t rb = __umul64hi(rx << (62 - qbit), mu) >> 1;
    rb *= prime;
    uint64_t c_lo = c;
    c_lo -= rb;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

__forceinline__ __device__ uint32_t Neal_mult_32(const uint32_t op1, const uint32_t op2, const uint32_t mu, const uint32_t prime, const uint32_t& qbit) {
    uint64_t c = (uint64_t)op1 * op2;
    uint32_t rx = c >> (qbit - 2);
    uint32_t rb = __umulhi(rx << (30 - qbit), mu) >> 1;
    rb *= prime;
    uint32_t c_lo = c;
    c_lo -= rb;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

__forceinline__ __device__ uint64_t Shoup_mult_64(const uint64_t op1, const uint64_t op2, const uint64_t psi, const uint64_t prime) {
    uint64_t c = __umul64hi(op1, psi);
    uint64_t c_lo = op1 * op2 - c * prime;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

__forceinline__ __device__ uint32_t Shoup_mult_32(const uint32_t op1, const uint32_t op2, const uint32_t psi, const uint32_t prime) {
    uint32_t c = __umulhi(op1, psi);
    uint32_t c_lo = op1 * op2 - c * prime;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

__forceinline__ __device__ uint64_t fp64himult(const uint64_t a, const uint64_t b) {

    const int lza = __clzll(a);
    const int lzb = __clzll(b);
    uint64_t aux_a = a << (lza - 11);
    uint64_t aux_b = b << (lzb - 11);

    aux_a &= ~(1ul << 52);
    aux_b &= ~(1ul << 52);

    aux_a |= 0x3FF0000000000000;
    aux_b |= 0x3FF0000000000000;

    const double da = *((double*)&aux_a), db = *((double*)&aux_b);

    const double dc = __dmul_rd(da, db);
    const uint64_t c = *((uint64_t*)&dc);

    uint64_t res = (c & 0x000FFFFFFFFFFFFF) | (1ul << 52);

    res >>= -21 + lza + lzb - ((c & (1ul << 62)) != 0);

    return res;
}

__forceinline__ __device__ uint64_t fp64himult_ver2(const uint64_t a, const uint64_t b) {
    const double da = __ll2double_rz(a), db = __ll2double_rz(b);

    const double dc = __dmul_rz(da, db);

    uint64_t aux = __double_as_longlong(dc);
    aux -= (53ul << 52);

    const uint64_t res = __double2ll_rz(__longlong_as_double(aux));

    return res;
}

__forceinline__ __device__ uint64_t Neal_mult_53(const uint64_t op1, const uint64_t op2, const uint64_t mu, const uint64_t prime, const uint32_t qbit) {

    const uint64_t rx = fp64himult_ver2(op1 << (53 - qbit), op2 << 2);
    uint64_t rb = fp64himult_ver2(rx << (51 - qbit), mu) >> 1;
    rb *= prime;
    uint64_t c_lo = op1 * op2;
    c_lo -= rb;
    c_lo &= 0x001FFFFFFFFFFFFFU;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

template <ALGO algo> __forceinline__ __device__ uint64_t modmult(const uint64_t a, const uint64_t b, const int primeid, const uint64_t shoup_b) {
    const uint64_t p = C_.primes[primeid];
    uint64_t res{ 0 };
    if constexpr (algo >= 1 && algo <= 2) {
    } else if constexpr (algo == 3) {
        res = Shoup_mult_64(a, b, shoup_b, p);
    } else if constexpr (algo == 4) {
        res = Neal_mult_64(a, b, C_.prime_better_barret_mu[primeid], p, C_.prime_bits[primeid]);
    } else if constexpr (algo == 5) {
        res = Neal_mult_53(a, b, C_.prime_better_barret_mu[primeid], p, C_.prime_bits[primeid]);
    } else {
        res = (__uint128_t)a * b % p;
    }
    return res;
}

template <ALGO algo> __device__ uint32_t modmult(const uint32_t a, const uint32_t b, const int primeid, const uint32_t shoup_b) {
    const uint32_t p = C_.primes[primeid];
    uint32_t res{ 0 };
    if constexpr (algo >= 1 && algo <= 2) {
    } else if constexpr (algo == 3) {
        res = Shoup_mult_32(a, b, shoup_b, p);
    } else if constexpr (algo == 4) {
        res = Neal_mult_32(a, b, C_.prime_better_barret_mu[primeid], p, C_.prime_bits[primeid]);
    } else {
        res = (uint64_t)a * (uint64_t)b % (uint64_t)p;
    }
    return res;
}

__forceinline__ __device__ uint64_t Neal_reduce_64(__uint128_t c, const uint64_t mu, const uint64_t prime, const uint32_t qbit) {

    uint64_t rx = c >> (qbit - 2);
    uint64_t rb = __umul64hi(rx << (62 - qbit), mu) >> 1;
    rb *= prime;
    uint64_t c_lo = c;
    c_lo -= rb;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

__forceinline__ __device__ uint32_t Neal_reduce_32(const uint64_t c, const uint32_t mu, const uint32_t prime, const uint32_t& qbit) {
    uint32_t rx = c >> (qbit - 2);
    uint32_t rb = __umulhi(rx << (30 - qbit), mu) >> 1;
    rb *= prime;
    uint32_t c_lo = c;
    c_lo -= rb;
    c_lo = (c_lo >= prime) ? c_lo - prime : c_lo;
    return c_lo;
}

__forceinline__ __device__ uint64_t Shoup_reduce_128(const __uint128_t x, const int primeid) {
    const uint64_t p = C_.primes[primeid];
    const uint64_t inv64 = C_.one_shoup[primeid];
    const uint64_t r64 = (uint64_t)0 - p * inv64;
    const uint64_t hi = (uint64_t)(x >> 64);
    const uint64_t lo = (uint64_t)x;

    const uint64_t q1 = __umul64hi(hi, C_.r64_shoup[primeid]);
    uint64_t t = hi * r64 - q1 * p;
    t = (t >= p) ? t - p : t;

    const uint64_t q2 = __umul64hi(lo, inv64);
    uint64_t u = lo - q2 * p;
    u = (u >= p) ? u - p : u;

    const uint64_t r = t + u;
    return (r >= p) ? r - p : r;
}

template <ALGO algo> __device__ uint32_t modreduce(const uint64_t a, const int primeid) {

    uint32_t res{ 0 };
    if constexpr (algo >= 0 && algo <= 2) {
        res = a % C_.primes[primeid];
    } else if constexpr (algo == 3 || algo == 4) {
        res = Neal_reduce_32(a, C_.prime_better_barret_mu[primeid], C_.primes[primeid], C_.prime_bits[primeid]);
    } else {
        assert("fp64 reduce not implemented" == nullptr);
    }
    return res;
}

template <ALGO algo> __device__ uint64_t modreduce(const __uint128_t a, const int primeid) {

    if constexpr (algo == ALGO_SHOUP) {

        return Shoup_reduce_128(a, primeid);
    } else if constexpr (algo >= 0 && algo <= 2) {
        return a % (__uint128_t)C_.primes[primeid];
    } else if constexpr (algo == 4) {
        return Neal_reduce_64(a, C_.prime_better_barret_mu[primeid], C_.primes[primeid], C_.prime_bits[primeid]);
    } else {
        assert("fp64 reduce not implemented" == nullptr);
    }
    return ULLONG_MAX;
}
}

#endif
