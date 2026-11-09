#include "VectorGPU.cuh"

namespace FIDESlib {
template <typename T>
VectorGPU<T>::VectorGPU(VectorGPU<T>&& v) noexcept : freeing(v.freeing), managed(v.managed), data(v.data), size(v.size), device(v.device) {
    v.freeing = true;
    v.managed = false;
}

template <typename T>
VectorGPU<T>::VectorGPU(T* data, const int size, const int device, const int offset)
: freeing(true), managed(false), data(data + offset), size(size), device(device) {
    assert(data != nullptr);
    {
        hipPointerAttribute_t att{};
        HIP_CHECK(hipPointerGetAttributes(&att, data));
        assert(att.type == hipMemoryTypeManaged || att.type == hipMemoryTypeDevice);
        assert(att.device == this->device);
    }
    HipCheckErrorModNoSync;
    assert(size > 0);

    Out(MEMORY, "Unmanaged vector construct OK");
}

template <typename T> VectorGPU<T>::~VectorGPU() {
    assert(freeing == true);
    Out(MEMORY, "Vector destruct OK");
}

template <typename T> void VectorGPU<T>::free(Stream& stream) {
    if (!managed) {
        return;
    }
    assert(!freeing);

    GPUfree(data, device, sizeof(T) * size, stream.ptr(), true);

    freeing = true;
    Out(MEMORY, "Managed vector free OK");
}

template <typename T>
VectorGPU<T>::VectorGPU(Stream& stream, const int size, const int device, const T* src)
: freeing(false), managed(true), data(nullptr), size(size), device(device) {
    assert(device >= 0);
    {
        int device_count = -1;
        HIP_CHECK(hipGetDeviceCount(&device_count));
        assert(device < device_count);
        (void)device_count;
    }
    {
        int dev = -1;
        HIP_CHECK(hipGetDevice(&dev));
        assert(dev == device);
        (void)dev;

    }
    int bytes = size * sizeof(T);

    if (size == 0) {
        managed = false;
        freeing = true;
    } else {

        data = (T*)GPUmalloc(device, bytes, stream.ptr(), true);

        if (src != nullptr) {
            HIP_CHECK(hipMemcpyAsync(data, src, bytes, hipMemcpyHostToDevice, stream.ptr()));
        }
    }
    Out(MEMORY, "Managed vector construct OK");
}

template class VectorGPU<int>;
template class VectorGPU<void*>;
template class VectorGPU<void**>;
template class VectorGPU<uint32_t>;
template class VectorGPU<uint64_t>;
}
