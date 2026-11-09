#ifndef GPUCKKS_RESCALE_CUH
#define GPUCKKS_RESCALE_CUH

#include "ConstantsGPU.cuh"
#include "ModMult.cuh"

namespace FIDESlib::CKKS {

template <typename T>
__device__ __forceinline__

    void
    SwitchModulus(T& a, const int om_pid, const int nm_pid) {
    const T om = C_.primes[om_pid];
    const T nm = C_.primes[nm_pid];
    const T halfQ{ om >> 1 };

    if (nm > om) {
        T diff{ nm - om };
        if (a > halfQ)
            a = a + diff;
    } else {

        T diff{ nm - modmult<ALGO_SHOUP>(om, 1, nm_pid, (T)C_.one_shoup[nm_pid]) };

        if (a > halfQ)
            a = a + diff;
        if (a >= nm) {

            a = modmult<ALGO_SHOUP>(a, 1, nm_pid, (T)C_.one_shoup[nm_pid]);
        }
    }
}

template <typename T> __global__ void SwitchModulus(const T* src, const int __grid_constant__ o_primeid, T* res, const int __grid_constant__ n_primeid);
}

#endif
