#include "parallel_for.hpp"
#include "CudaUtils.cuh"
#include <cassert>
#include <omp.h>

void FIDESlib::parallel_for(int init, int end, int increment, const std::function<void(int)>& f) {
#pragma omp parallel num_threads((end - init) / increment)
    {
        assert(omp_get_num_threads() == (end - init) / increment);
        int i = init + increment * omp_get_thread_num();

        f(i);

    }
    if (omp_get_level() == 0)
        stream_clock_barrier();
}

void FIDESlib::openmp_synchronize() {
    stream_publish_snapshot();
#pragma omp barrier
    if (omp_get_level() == 1) {
#pragma omp single
        stream_clock_barrier();
    }
}
