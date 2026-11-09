#ifndef FIDESLIB_VECTORGPU_CUH
#define FIDESLIB_VECTORGPU_CUH
#include "CudaUtils.cuh"
#include "LogUtil.hpp"
#include <cassert>
#include <hip/hip_runtime.h>
#include <type_traits>
#include <vector>

namespace FIDESlib {
template <typename T> class VectorGPU {
    static_assert(std::is_trivially_copyable_v<T>);
    bool freeing;
    bool managed;

  public:
    T* data;
    const int size;
    const int device;

    VectorGPU(VectorGPU<T>&& v) noexcept;

    VectorGPU<T>& operator=(VectorGPU<T>& other) = delete;
    VectorGPU<T>& operator=(const VectorGPU<T>& v) = delete;
    VectorGPU(const VectorGPU<T>& v) = delete;
    VectorGPU(T* data, const int size, const int device, const int offset = 0);
    VectorGPU(Stream& stream, const int size, const int device, const T* src = nullptr);
    void free(Stream& stream);
    ~VectorGPU();
};
}
#endif
