#include <algorithm>
#include <iomanip>

#include <gtest/gtest.h>

#include "CKKS/Context.cuh"
#include "CKKS/Limb.cuh"
#include "ConstantsGPU.cuh"
#include "CudaUtils.cuh"
#include "ModMult.cuh"
#include "ParametrizedTest.cuh"

namespace FIDESlib::Testing {
class LimbKernelTest : public FIDESlibParametrizedTest {};

class LimbKernelTest32 : public FIDESlibParametrizedTest {};

TEST_P(LimbKernelTest, AllLimbKernel32) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs = devices;

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    HipCheckErrorMod;

    for (int l : { 0 }) {
        (void)l;
        HIP_CHECK(hipSetDevice(GPUs[0]));
        FIDESlib::Stream s;
        s.init();

        FIDESlib::CKKS::Limb<uint32_t> limb(cc, 0, s, 0);
        FIDESlib::CKKS::LimbImpl limb2(FIDESlib::CKKS::Limb<uint32_t>(cc, 0, s, 0));

        std::vector<uint32_t> v(cc.N, 10);
        std::vector<uint32_t> v2(cc.N, 0);

        limb.load(v);
        limb.store(v2);
        FIDESlib::HipHostSync();

        ASSERT_EQ(v, v2);
        assert(v2[0] == 10);

        std::get<FIDESlib::U32>(limb2).load(v);

        std::vector<uint32_t> v3(cc.N, 20);

        limb.add(limb2, cc.N / 2);

        limb.store(v2);
        FIDESlib::HipHostSync();
        for (int i = 0; i < cc.N; ++i)
            if (v2[i] != v3[i])
                std::cout << i << std::endl;
        ASSERT_EQ(v2, v3);
        ASSERT_NE(v, v2);

        limb.sub(limb2, cc.N / 2);

        limb.store(v2);
        ASSERT_NE(v2, v3);
        ASSERT_EQ(v, v2);

    }
    HipCheckErrorMod;
}

TEST_P(LimbKernelTest, AllLimbKernel64) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs = devices;

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    HipCheckErrorMod;

    for (int l : { 0 }) {
        (void)l;
        HIP_CHECK(hipSetDevice(GPUs[0]));
        FIDESlib::Stream s;
        s.init();

        FIDESlib::CKKS::Limb<uint64_t> limb(cc, 0, s, 0);
        FIDESlib::CKKS::LimbImpl limb2(FIDESlib::CKKS::Limb<uint64_t>(cc, 0, s, 0));

        std::vector<uint64_t> v(cc.N, 10);
        std::vector<uint64_t> v2(cc.N, 0);

        limb.load(v);
        limb.store(v2);
        FIDESlib::HipHostSync();

        ASSERT_EQ(v, v2);
        assert(v2[0] == 10);

        std::get<FIDESlib::U64>(limb2).load(v);

        std::vector<uint64_t> v3(cc.N, 20);

        limb.add(limb2, cc.N / 2);

        limb.store(v2);
        FIDESlib::HipHostSync();
        for (int i = 0; i < cc.N; ++i)
            if (v2[i] != v3[i])
                std::cout << i << std::endl;
        ASSERT_EQ(v2, v3);
        ASSERT_NE(v, v2);

        limb.sub(limb2, cc.N / 2);

        limb.store(v2);
        FIDESlib::HipHostSync();
        ASSERT_NE(v2, v3);
        ASSERT_EQ(v, v2);

    }
    HipCheckErrorMod;
}

TEST_P(LimbKernelTest, TestMultKernel64) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs = devices;

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    FIDESlib::Constants& host_constants = FIDESlib::CKKS::GetCurrentContext()->precom.constants[0];

    HipCheckErrorMod;

    for (int i = 0; i <= cc.L + cc.K; ++i)
        for (int l : { 0 }) {
            (void)l;
            HIP_CHECK(hipSetDevice(GPUs[0]));
            FIDESlib::Stream s;
            s.init();

            FIDESlib::CKKS::Limb<uint64_t> limb(cc, GPUs[0], s, i);
            FIDESlib::CKKS::Limb<uint64_t> limb2(cc, GPUs[0], s, i);

            std::vector<uint64_t> v(cc.N, 10);
            std::vector<uint64_t> v2(cc.N, 0);
            for (auto& e : v2)
                e = (uint64_t)rand() * rand() % hC_.primes[i];

            limb.load(v);
            limb2.load(v2);

            std::vector<uint64_t> v3(v);
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < cc.N; ++k)
                    v3[k] = ((__uint128_t)v3[k]) * ((__uint128_t)v2[k]) % ((__uint128_t)hC_.primes[i]);

                FIDESlib::mult_<uint64_t, FIDESlib::ALGO_NATIVE><<<cc.N / 256, 256, 0, limb.stream.ptr()>>>(limb.v.data, limb2.v.data, i, cc.N);

                limb.store(v);

                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
                for (int i = 0; i < cc.N; ++i)
                    if (v[i] != v3[i])
                        std::cout << i << std::endl;
                ASSERT_EQ(v, v3);
            }

        }
    HipCheckErrorMod;
}

TEST_P(LimbKernelTest, TestBetterBarretMultKernel64) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs;
    for (int i = 0; i < devcount; ++i)
        GPUs.push_back(i);

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    FIDESlib::Constants& host_constants = FIDESlib::CKKS::GetCurrentContext()->precom.constants[0];

    HipCheckErrorMod;

    for (int its = 0; its < 10; ++its) {
        for (int i = 0; i <= cc.L + cc.K; ++i) {
            HIP_CHECK(hipSetDevice(GPUs[0]));
            FIDESlib::Stream s;
            s.init();

            FIDESlib::CKKS::Limb<uint64_t> limb(cc, GPUs[0], s, i);
            FIDESlib::CKKS::Limb<uint64_t> limb2(cc, GPUs[0], s, i);

            std::vector<uint64_t> v(cc.N, rand() * rand() % hC_.primes[i]);
            std::vector<uint64_t> v2(cc.N, 0);
            for (auto& e : v2)
                e = (uint64_t)rand() * rand() % hC_.primes[i];

            limb.load(v);
            limb2.load(v2);

            std::vector<uint64_t> v3(v);
            for (int j = 0; j < 10; ++j) {
                for (int k = 0; k < cc.N; ++k)
                    v3[k] = ((__uint128_t)v3[k]) * ((__uint128_t)v2[k]) % ((__uint128_t)hC_.primes[i]);

                FIDESlib::mult_<uint64_t, FIDESlib::ALGO_BARRETT><<<cc.N / 256, 256, 0, limb.stream.ptr()>>>(limb.v.data, limb2.v.data, i, cc.N);

                limb.store(v);
                FIDESlib::HipHostSync();
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
                for (int k = 0; k < cc.N; ++k)
                    if (v[k] != v3[k]) {
                        std::cout << i << ":" << k << " " << v[k] << " " << v3[k] << std::endl;
                    }
                ASSERT_EQ(v, v3);
            }

        }
    }
}

TEST_P(LimbKernelTest, Test53bitFp64debMultKernel64) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs;
    for (int i = 0; i < devcount; ++i)
        GPUs.push_back(i);

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    FIDESlib::Constants& host_constants = FIDESlib::CKKS::GetCurrentContext()->precom.constants[0];

    HipCheckErrorMod;

    for (int its = 0; its < 10; ++its) {
        for (int i = 0; i <= cc.L + cc.K; ++i) {
            if (hC_.prime_bits[i] >= 53 - 1)
                continue;

            HIP_CHECK(hipSetDevice(GPUs[0]));
            FIDESlib::Stream s;
            s.init();

            FIDESlib::CKKS::Limb<uint64_t> limb(cc, GPUs[0], s, i);
            FIDESlib::CKKS::Limb<uint64_t> limb2(cc, GPUs[0], s, i);

            std::vector<uint64_t> v(cc.N, rand() * rand() % hC_.primes[i]);
            std::vector<uint64_t> v2(cc.N, 0);
            for (auto& e : v2)
                e = (uint64_t)rand() * rand() % hC_.primes[i];

            limb.load(v);
            limb2.load(v2);

            std::vector<uint64_t> v3(v);
            for (int j = 0; j < 10; ++j) {
                for (int k = 0; k < cc.N; ++k)
                    v3[k] = ((__uint128_t)v3[k]) * ((__uint128_t)v2[k]) % ((__uint128_t)hC_.primes[i]);

                FIDESlib::mult_<uint64_t, FIDESlib::ALGO_BARRETT_FP64><<<cc.N / 256, 256, 0, limb.stream.ptr()>>>(limb.v.data, limb2.v.data, i, cc.N);

                limb.store(v);
                FIDESlib::HipHostSync();
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
                for (int k = 0; k < cc.N; ++k)
                    if (v[k] != v3[k]) {
                        std::cout << std::hex << i << ":" << k << " " << v[k] << " " << v3[k] << std::endl;
                    }
                ASSERT_EQ(v, v3);
            }

        }
    }
}

TEST_P(LimbKernelTest, TestBarretPsiKernel64) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs;
    for (int i = 0; i < devcount; ++i)
        GPUs.push_back(i);

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    FIDESlib::Constants& host_constants = FIDESlib::CKKS::GetCurrentContext()->precom.constants[0];

    HipCheckErrorMod;

    for (int its = 0; its < 10; ++its) {
        for (int i = 0; i <= cc.L + cc.K; ++i) {
            if (hC_.prime_bits[i] >= 53 - 1)
                continue;

            HIP_CHECK(hipSetDevice(GPUs[0]));
            FIDESlib::Stream s;
            s.init();

            FIDESlib::CKKS::Limb<uint64_t> limb(cc, GPUs[0], s, i);
            FIDESlib::CKKS::Limb<uint64_t> limb2(cc, GPUs[0], s, i);

            std::vector<uint64_t> v(cc.N, rand() * rand() % hC_.primes[i]);
            std::vector<uint64_t> v2(cc.N, rand() * rand() % hC_.primes[i]);

            uint64_t aux_psi = (__uint128_t)(v2[0] << 1) * (1ul << 63) / hC_.primes[i];
            limb.load(v);
            limb2.load(v2);

            std::vector<uint64_t> v3(v);
            for (int j = 0; j < 10; ++j) {
                for (int k = 0; k < cc.N; ++k)
                    v3[k] = ((__uint128_t)v3[k]) * ((__uint128_t)v2[k]) % ((__uint128_t)hC_.primes[i]);

                FIDESlib::scalar_mult_<uint64_t, FIDESlib::ALGO_SHOUP><<<cc.N / 256, 256, 0, limb.stream.ptr()>>>(limb.v.data, v2[0], i, aux_psi);

                limb.store(v);
                FIDESlib::HipHostSync();
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
                for (int k = 0; k < cc.N; ++k)
                    if (v[k] != v3[k]) {
                        std::cout << std::hex << i << ":" << k << " " << v[k] << " " << v3[k] << std::endl;
                    }
                ASSERT_EQ(v, v3);
            }

        }
    }
}

TEST_P(LimbKernelTest32, TestMultKernel32) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs;
    for (int i = 0; i < devcount; ++i)
        GPUs.push_back(i);

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    FIDESlib::Constants& host_constants = FIDESlib::CKKS::GetCurrentContext()->precom.constants[0];

    HipCheckErrorMod;

    std::vector<int> limbs(cc.L + cc.K);
    std::iota(limbs.begin(), limbs.end(), 0);

    std::for_each(limbs.begin(), limbs.end(), [&](int i) {
        HIP_CHECK(hipSetDevice(GPUs[0]));
        FIDESlib::Stream s;
        s.init();

        FIDESlib::CKKS::Limb<uint32_t> limb(cc, GPUs[0], s, i);
        FIDESlib::CKKS::Limb<uint32_t> limb2(cc, GPUs[0], s, i);

        std::vector<uint32_t> v(cc.N, 1);
        std::vector<uint32_t> v2(cc.N, 0);

        for (uint64_t j = 0; j < hC_.primes[i] && j < 1000000; j += cc.N) {
            for (uint64_t k = 0; k < (uint64_t)cc.N; ++k) {
                v2[k] = k + j;
            }

            limb.load(v);
            limb2.load(v2);

            std::vector<uint32_t> v3(v);
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < cc.N; ++k)
                    v3[k] = ((__uint128_t)v3[k]) * ((__uint128_t)v2[k]) % ((__uint128_t)hC_.primes[i]);

                FIDESlib::mult_<uint32_t, FIDESlib::ALGO_NATIVE><<<cc.N / 256, 256, 0, limb.stream.ptr()>>>(limb.v.data, limb2.v.data, i, cc.N);

                limb.store(v);
                FIDESlib::HipHostSync();
                HipCheckErrorMod;

                ASSERT_EQ(v, v3);
            }
        }

    });

    HipCheckErrorMod;
}

TEST_P(LimbKernelTest32, TestBetterBarretMultKernel32) {
    int devcount = -1;
    HIP_CHECK(hipGetDeviceCount(&devcount));

    std::vector<int> GPUs;
    for (int i = 0; i < devcount; ++i)
        GPUs.push_back(i);

    FIDESlib::CKKS::Context cc_ = CKKS::GenCryptoContextGPU(fideslibParams, GPUs);
    FIDESlib::CKKS::ContextData& cc = *cc_;
    FIDESlib::Constants& host_constants = FIDESlib::CKKS::GetCurrentContext()->precom.constants[0];

    HipCheckErrorMod;

    for (int i = 0; i <= cc.L + cc.K; ++i)
        for (int l : { 0 }) {
            (void)l;
            HIP_CHECK(hipSetDevice(GPUs[0]));
            FIDESlib::Stream s;
            s.init();

            FIDESlib::CKKS::Limb<uint32_t> limb(cc, GPUs[0], s, i);
            FIDESlib::CKKS::Limb<uint32_t> limb2(cc, GPUs[0], s, i);

            std::vector<uint32_t> v(cc.N, 10);
            std::vector<uint32_t> v2(cc.N, 0);
            for (auto& i : v2)
                i = rand() % hC_.primes[i];

            limb.load(v);
            limb2.load(v2);

            std::vector<uint32_t> v3(v);
            for (int j = 0; j < 4; ++j) {
                for (int k = 0; k < cc.N; ++k)
                    v3[k] = ((__uint128_t)v3[k]) * ((__uint128_t)v2[k]) % ((__uint128_t)hC_.primes[i]);

                FIDESlib::mult_<uint32_t, FIDESlib::ALGO_BARRETT><<<cc.N / 256, 256, 0>>>(limb.v.data, limb2.v.data, i, cc.N);

                limb.store(v);
                FIDESlib::HipHostSync();
                HIP_CHECK(hipDeviceSynchronize());
                HipCheckErrorMod;
                for (int k = 0; k < cc.N; ++k)
                    if (v[k] != v3[k]) {
                        std::cout << i << ":" << k << " " << v[k] << " " << v3[k] << std::endl;
                    }
                ASSERT_EQ(v, v3);
            }

        }
    HipCheckErrorMod;
}

INSTANTIATE_TEST_SUITE_P(LimbKernelTests, LimbKernelTest, testing::Values(params64_13, params64_14, params64_15, params64_16));

INSTANTIATE_TEST_SUITE_P(LimbKernelTests, LimbKernelTest32, testing::Values(params32_15));
}
