#include <errno.h>
#include <iomanip>

#include <gtest/gtest.h>

#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/Limb.cuh"
#include "CKKS/Parameters.cuh"
#include "CKKS/RNSPoly.cuh"
#include "ParametrizedTest.cuh"
#include "VectorGPU.cuh"

namespace FIDESlib::Testing {
class BaseTest : public FIDESlibParametrizedTest {};

TEST_P(BaseTest, ConstructVectorGPU) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));
    for (int i = 0; i < devcount; ++i) {
        HIP_CHECK(hipSetDevice(i));
        FIDESlib::Stream s;
        s.init();
        HipCheckErrorMod;
        FIDESlib::VectorGPU<int> gpuvec(s, 1, i);

        gpuvec.free(s);

    }
    HipCheckErrorMod;

    for (int i = 0; i < devcount; ++i) {
        HIP_CHECK(hipSetDevice(i));
        FIDESlib::Stream s;
        s.init();
        FIDESlib::Stream s2;
        s2.init();
        FIDESlib::VectorGPU<int> gpuvec(s, 1, i);

        HIP_CHECK(hipStreamSynchronize(s.ptr()));

        gpuvec.free(s2);

    }
    HipCheckErrorMod;

    for (int i = 0; i < devcount; ++i) {
        HIP_CHECK(hipSetDevice(i));
        int* ptr;
        HIP_CHECK(hipMalloc(&ptr, 1));

        FIDESlib::VectorGPU<int> gpuvec(ptr, 1, i);

        HIP_CHECK(hipFree(ptr));

    }
    HipCheckErrorMod;

    for (int i = 0; i < devcount; ++i) {
        HIP_CHECK(hipSetDevice(i));
        int* ptr;
        HIP_CHECK(hipMalloc(&ptr, 10));

        FIDESlib::VectorGPU<int> gpuvec(ptr, 5, i, 5);

        HIP_CHECK(hipFree(ptr));

    }
    HipCheckErrorMod;

    GTEST_ASSERT_TRUE(true);
}

TEST_P(BaseTest, ConstructLimb) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs;
    for (int i = 0; i < devcount; ++i) {
        GPUs.push_back(i);
    }
    HipCheckErrorMod;

    FIDESlib::CKKS::Context cc = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);

    for (int i = 0; i < devcount; ++i) {
        HIP_CHECK(hipSetDevice(i));
        FIDESlib::Stream s;
        s.init();

        FIDESlib::CKKS::Limb<uint32_t> limb(*cc, i, s);
        FIDESlib::CKKS::Limb<uint64_t> limb2(*cc, i, s);
        FIDESlib::CKKS::Limb<uint32_t> limb3(*cc, i, s, 0);
        FIDESlib::CKKS::Limb<uint64_t> limb4(*cc, i, s, 1);

    }
    HipCheckErrorMod;

    HipCheckErrorMod;
}

TEST_P(BaseTest, ConstructRNSPoly) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs = devices;

    FIDESlib::CKKS::Context cc = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);

    HipCheckErrorMod;
    FIDESlib::Stream s;
    FIDESlib::Stream s2;
    FIDESlib::Stream s3;
    s2.init();
    s3.init();
    FIDESlib::Stream s4;

    {
        FIDESlib::CKKS::RNSPoly poly(*cc);

    }

    {
        FIDESlib::CKKS::RNSPoly poly(*cc, 2);

    }

    {
        FIDESlib::CKKS::RNSPoly poly(*cc, cc->L);

    }

    HipCheckErrorMod;
}

TEST_P(BaseTest, ConstructRNSPolySimulateMultiGPU) {
    std::vector<int> GPUs{ 0, 0 };

    FIDESlib::CKKS::Context cc = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    ;

    HipCheckErrorMod;

    {
        FIDESlib::CKKS::RNSPoly poly(*cc);

    }

    {
        FIDESlib::CKKS::RNSPoly poly(*cc, 2);

    }

    HipCheckErrorMod;
}

TEST_P(BaseTest, ConstructCiphertext) {
    std::vector<int> GPUs = devices;

    FIDESlib::CKKS::Context cc = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);

    HipCheckErrorMod;

    {
        FIDESlib::CKKS::Ciphertext c(cc);

    }

    HipCheckErrorMod;
}

INSTANTIATE_TEST_SUITE_P(BaseTests, BaseTest, testing::Values(params64_13, params64_14, params64_15, params64_16, params32_15));
}
