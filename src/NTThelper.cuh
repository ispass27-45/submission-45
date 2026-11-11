#ifndef GPUCKKS_NTTHELPER_CUH
#define GPUCKKS_NTTHELPER_CUH

constexpr bool NEGACYCLIC = true;

namespace FIDESlib {
template <typename T>
__device__ __inline__

    void
    swap(T& a, T& b) {
    T c = a;
    a = b;
    b = c;
}

#ifndef FIDESLIB_NUM_XCD
#define FIDESLIB_NUM_XCD 6
#endif
#ifndef FIDESLIB_L2_LINE
#define FIDESLIB_L2_LINE 128
#endif

__device__ __forceinline__ uint32_t ntt_logical_block() {
    constexpr uint32_t XCD = FIDESLIB_NUM_XCD, GRP = FIDESLIB_L2_LINE / (4 * sizeof(uint64_t)), CHUNK = XCD * GRP;
    static_assert(GRP >= 1, "FIDESLIB_L2_LINE below one block's row");
    const uint32_t G = gridDim.x * gridDim.y;
    const uint32_t p = blockIdx.x + blockIdx.y * gridDim.x;
    if (p >= G - G % CHUNK)
        return p;
    const uint32_t x = p % XCD, s = p / XCD;
    return (s / GRP) * CHUNK + x * GRP + (s % GRP);
}

#define NTT_BID_X (::FIDESlib::ntt_logical_block() % gridDim.x)
#define NTT_BID_Y (::FIDESlib::ntt_logical_block() / gridDim.x)

#define A(i) (((T*)buffer) + 2 * blockDim.x * (i))

#define OFFSET_T(i) ((blockDim.x * 2 * M) * NTT_BID_X + 2 * blockDim.x * (i) + 2 * threadIdx.x)

#define OFFSET_2T(i) ((blockDim.x * M) * NTT_BID_X + blockDim.x * (i) + threadIdx.x)

template <typename T, ALGO algo = ALGO_SHOUP>
__device__ __forceinline__

    void
    CT_butterfly(T& c, T& d, T psi, const int primeid, T shoup_psi = 2) {
    T a = c;
    T b = d;
    if constexpr (algo == 1) {
    } else if constexpr (algo == 2) {
        const uint64_t hi = __umul64hi(b, shoup_psi);
        b = b * psi - hi * C_.primes[primeid];
        d = a - b;
        c = a + b;
    } else if constexpr (algo == 3) {
        b = modmult<algo>(b, psi, primeid, shoup_psi);
        c = modadd(a, b, primeid);
        d = modsub(a, b, primeid);
    } else if constexpr (algo <= 5) {

        b = modmult<algo>(b, psi, primeid);

        c = modadd(a, b, primeid);
        d = modsub(a, b, primeid);
    }
}

template <typename T, ALGO algo = ALGO_SHOUP>
__device__ __forceinline__

    void
    GS_butterfly(T& c, T& d, T psi, const int primeid, T shoup_psi = 2) {
    T a = c;
    T b = d;
    if constexpr (algo == 1) {
    } else if constexpr (algo == 2) {
        d = a - b;
        c = a + b;
        const uint64_t hi = __umul64hi(d, shoup_psi);
        d = d * psi - hi * C_.primes[primeid];
    } else if constexpr (algo == 3) {
        c = modadd(a, b, primeid);
        b = modsub(a, b, primeid);
        d = modmult<algo>(b, psi, primeid, shoup_psi);
    } else if constexpr (algo <= 5) {

        c = modadd(a, b, primeid);
        b = modsub(a, b, primeid);

        d = modmult<algo>(b, psi, primeid);

    }
}

template <typename T> __global__ void Bit_Reverse(T* dat, uint32_t N) {
    int idx = threadIdx.x + blockDim.x * blockIdx.x;
    uint32_t br_idx = __brev(idx) >> (__clz(N) + 1);
    if (br_idx > idx) {
        T a = dat[idx];
        T b = dat[br_idx];
        dat[idx] = b;
        dat[br_idx] = a;
    }
}

template __global__ void Bit_Reverse(uint32_t* dat, uint32_t N);

template __global__ void Bit_Reverse(uint64_t* dat, uint32_t N);
}
#endif
