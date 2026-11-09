#include "ParametrizedTest.cuh"

#include <CKKS/Ciphertext.cuh>
#include <CKKS/OpenFheCompat.cuh>
#include <CKKS/Plaintext.cuh>
#include <CKKS/openfhe-interface/RawCiphertext.cuh>

#include <algorithm>
#include <any>
#include <cmath>
#include <complex>
#include <cstdio>
#include <fideslib.hpp>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

using namespace fideslib;

namespace FIDESlib::Testing {

static std::vector<int> TestDevices() {
    const char* env = getenv("FIDESLIB_USE_NUM_GPUS");
    const int n = env && *env ? std::max(1, atoi(env)) : 1;
    std::vector<int> devices(n);
    for (int i = 0; i < n; ++i)
        devices[i] = i;
    return devices;
}

TEST(OpenFHECompatTests, OpenFheNoFma) {
    EXPECT_FALSE(FIDESlib::CKKS::OpenFheHasFma())
        << "OpenFHE was built with FMA-enabling flags: " << FIDESlib::CKKS::OpenFheFmaFlags();
    EXPECT_NO_THROW(FIDESlib::CKKS::CheckOpenFheFpCompat());
}

TEST(OpenFHECompatTests, EvalFastRotation) {
    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cRot1 = cc->EvalFastRotation(ctxt, 1, 2 * cc->GetRingDimension(), cc->EvalFastRotationPrecompute(ctxt));

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cRot2 = cc->EvalFastRotation(ctxt, 1, 2 * cc->GetRingDimension(), cc->EvalFastRotationPrecompute(ctxt));

    ASSERT_EQ_CIPHERTEXT(cRot1, cRot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cRot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cRot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalRotate) {
    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cRot1 = cc->EvalRotate(ctxt, 1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cRot2 = cc->EvalRotate(ctxt, 1);

    ASSERT_EQ_CIPHERTEXT(cRot1, cRot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cRot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cRot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, AccumulateSum) {
    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<int32_t> accIndices;
    for (uint32_t s = 1; s < batchSize; s *= PARTIAL_SUM_RADIX)
        for (uint32_t idx = s; idx < batchSize && idx < PARTIAL_SUM_RADIX * s; idx += s)
            accIndices.push_back(static_cast<int32_t>(idx));
    cc->EvalRotateKeyGen(keys.secretKey, accIndices);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cAcc1 = cc->AccumulateSum(ctxt, batchSize, 1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cAcc2 = cc->AccumulateSum(ctxt, batchSize, 1);

    ASSERT_EQ_CIPHERTEXT(cAcc1, cAcc2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cAcc1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cAcc2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrap) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapIterative) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt, 2, 10);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt, 2, 10);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapIterativeFixedAuto) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt, 2, 10);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt, 2, 10);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapStCFirst) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0, true,  true);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt =
        cc->MakeCKKSPackedPlaintext(x, 1, (multDepth + 1) - (levelBudget[1] + 2), nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapStCFirstAboveTarget) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0, true,  true);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    const uint32_t targetLevel = (multDepth + 1) - (levelBudget[1] + 2);
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, targetLevel - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrapStCFirst(ctxt, 1, 0);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrapStCFirst(ctxt, 1, 0);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapStCFirstDirect) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0, true, true);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt =
        cc->MakeCKKSPackedPlaintext(x, 1, (multDepth + 1) - (levelBudget[1] + 2), nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrapStCFirst(ctxt, 1, 0);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrapStCFirst(ctxt, 1, 0);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapStCFirstIterative) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0, true, true);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt =
        cc->MakeCKKSPackedPlaintext(x, 1, (multDepth + 1) - (levelBudget[1] + 2), nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt, 2, 10);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt, 2, 10);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapStCFirstFixedAuto) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0, true, true);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt =
        cc->MakeCKKSPackedPlaintext(x, 1, (multDepth + 1) - (levelBudget[1] + 2), nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapStCFirstIterativeFixedManual) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDMANUAL);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0, true, true);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt =
        cc->MakeCKKSPackedPlaintext(x, 1, (multDepth + 1) - (levelBudget[1] + 2), nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt, 2, 10);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt, 2, 10);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapDense) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t ringDim = 1 << 12;
    uint32_t numSlots = ringDim / 2;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(numSlots);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(ringDim);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(numSlots);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(numSlots);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapLT) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 1, 1 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapSlots64) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 64;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapFixedManual) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDMANUAL);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapDenseFixedManual) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t ringDim = 1 << 12;
    uint32_t numSlots = ringDim / 2;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDMANUAL);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(numSlots);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(ringDim);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };

    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 10);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(numSlots);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(numSlots);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseEncaps) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_ENCAPSULATED);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices(TestDevices());
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapFlexExt) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTOEXT);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapDenseFlexExt) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t ringDim = 1 << 12;
    uint32_t numSlots = ringDim / 2;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTOEXT);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(numSlots);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(ringDim);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(numSlots);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(numSlots);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapLTFixedManual) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDMANUAL);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 1, 1 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseSecret) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseDense) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t ringDim = 1 << 12;
    uint32_t numSlots = ringDim / 2;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(numSlots);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(ringDim);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(numSlots);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(numSlots);

    ASSERT_ERROR_OK(r1, r2);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseLT) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 1, 1 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseMultiLevel) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 1, 2 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);
}

TEST(OpenFHECompatTests, EvalBootstrapDenseMultiLevel) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 1, 2 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseEncapsDense) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t ringDim = 1 << 12;
    uint32_t numSlots = ringDim / 2;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_ENCAPSULATED);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(numSlots);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(ringDim);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(numSlots);

    cc->SetDevices(TestDevices());
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(numSlots);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseEncapsLT) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_ENCAPSULATED);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 1, 1 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    cc->SetDevices(TestDevices());
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapSparseEncapsIterative) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(SPARSE_ENCAPSULATED);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);
    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt, 2, 10);

    cc->SetDevices(TestDevices());
    cc->LoadContext(keys.publicKey);
    auto cBoot2 = cc->EvalBootstrap(ctxt, 2, 10);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1, r2;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);
    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, EvalBootstrapFixedAuto) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FIXEDAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);

    ASSERT_EQ_CIPHERTEXT(cBoot1, cBoot2);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

static CryptoContext<DCRTPoly> MakeSmallContext(uint32_t multDepth, ScalingTechnique st = FLEXIBLEAUTO) {
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(st);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(50);
    parameters.SetBatchSize(8);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    return cc;
}

TEST(OpenFHECompatTests, EvalArithmetic) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalAdd(ct1, ct2);
    auto cAddSc = cc->EvalAdd(ct1, 0.5);
    auto cSub = cc->EvalSub(ct1, ct2);
    auto cSubSc = cc->EvalSub(ct1, 0.25);
    auto cNeg = cc->EvalNegate(ct1);
    auto cMult = cc->EvalMult(ct1, ct2);
    auto cMultSc = cc->EvalMult(ct1, 1.5);
    auto cSq = cc->EvalSquare(ct1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAdd = cc->EvalAdd(ct1, ct2);
    auto gAddSc = cc->EvalAdd(ct1, 0.5);
    auto gSub = cc->EvalSub(ct1, ct2);
    auto gSubSc = cc->EvalSub(ct1, 0.25);
    auto gNeg = cc->EvalNegate(ct1);
    auto gMult = cc->EvalMult(ct1, ct2);
    auto gMultSc = cc->EvalMult(ct1, 1.5);
    auto gSq = cc->EvalSquare(ct1);

    ASSERT_EQ_CIPHERTEXT(cAdd, gAdd);
    ASSERT_EQ_CIPHERTEXT(cAddSc, gAddSc);
    ASSERT_EQ_CIPHERTEXT(cSub, gSub);
    ASSERT_EQ_CIPHERTEXT(cSubSc, gSubSc);
    ASSERT_EQ_CIPHERTEXT(cMult, gMult);
    ASSERT_EQ_CIPHERTEXT(cMultSc, gMultSc);
    ASSERT_EQ_CIPHERTEXT(cSq, gSq);
    ASSERT_EQ_CIPHERTEXT(cNeg, gNeg);
}

TEST(OpenFHECompatTests, EvalArithmeticFlexExt) {
    auto cc = MakeSmallContext(4, FLEXIBLEAUTOEXT);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalAdd(ct1, ct2);
    auto cAddSc = cc->EvalAdd(ct1, 0.5);
    auto cSub = cc->EvalSub(ct1, ct2);
    auto cSubSc = cc->EvalSub(ct1, 0.25);
    auto cNeg = cc->EvalNegate(ct1);
    auto cMult = cc->EvalMult(ct1, ct2);
    auto cMultSc = cc->EvalMult(ct1, 1.5);
    auto cSq = cc->EvalSquare(ct1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAdd = cc->EvalAdd(ct1, ct2);
    auto gAddSc = cc->EvalAdd(ct1, 0.5);
    auto gSub = cc->EvalSub(ct1, ct2);
    auto gSubSc = cc->EvalSub(ct1, 0.25);
    auto gNeg = cc->EvalNegate(ct1);
    auto gMult = cc->EvalMult(ct1, ct2);
    auto gMultSc = cc->EvalMult(ct1, 1.5);
    auto gSq = cc->EvalSquare(ct1);

    ASSERT_EQ_CIPHERTEXT(cAdd, gAdd);
    ASSERT_EQ_CIPHERTEXT(cAddSc, gAddSc);
    ASSERT_EQ_CIPHERTEXT(cSub, gSub);
    ASSERT_EQ_CIPHERTEXT(cSubSc, gSubSc);
    ASSERT_EQ_CIPHERTEXT(cMult, gMult);
    ASSERT_EQ_CIPHERTEXT(cMultSc, gMultSc);
    ASSERT_EQ_CIPHERTEXT(cSq, gSq);
    ASSERT_EQ_CIPHERTEXT(cNeg, gNeg);
}

TEST(OpenFHECompatTests, EvalArithmeticFixedAuto) {
    auto cc = MakeSmallContext(4, FIXEDAUTO);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalAdd(ct1, ct2);
    auto cAddSc = cc->EvalAdd(ct1, 0.5);
    auto cSub = cc->EvalSub(ct1, ct2);
    auto cSubSc = cc->EvalSub(ct1, 0.25);
    auto cNeg = cc->EvalNegate(ct1);
    auto cMult = cc->EvalMult(ct1, ct2);
    auto cMultSc = cc->EvalMult(ct1, 1.5);
    auto cSq = cc->EvalSquare(ct1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAdd = cc->EvalAdd(ct1, ct2);
    auto gAddSc = cc->EvalAdd(ct1, 0.5);
    auto gSub = cc->EvalSub(ct1, ct2);
    auto gSubSc = cc->EvalSub(ct1, 0.25);
    auto gNeg = cc->EvalNegate(ct1);
    auto gMult = cc->EvalMult(ct1, ct2);
    auto gMultSc = cc->EvalMult(ct1, 1.5);
    auto gSq = cc->EvalSquare(ct1);

    ASSERT_EQ_CIPHERTEXT(cAdd, gAdd);
    ASSERT_EQ_CIPHERTEXT(cAddSc, gAddSc);
    ASSERT_EQ_CIPHERTEXT(cSub, gSub);
    ASSERT_EQ_CIPHERTEXT(cSubSc, gSubSc);
    ASSERT_EQ_CIPHERTEXT(cMult, gMult);
    ASSERT_EQ_CIPHERTEXT(cMultSc, gMultSc);
    ASSERT_EQ_CIPHERTEXT(cSq, gSq);
    ASSERT_EQ_CIPHERTEXT(cNeg, gNeg);
}

TEST(OpenFHECompatTests, EvalArithmeticPt) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);

    auto cAddPt = cc->EvalAdd(ct1, ptxt2);
    auto cSubPt = cc->EvalSub(ct1, ptxt2);
    auto cMultPt = cc->EvalMult(ct1, ptxt2);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAddPt = cc->EvalAdd(ct1, ptxt2);
    auto gSubPt = cc->EvalSub(ct1, ptxt2);
    auto gMultPt = cc->EvalMult(ct1, ptxt2);

    ASSERT_EQ_CIPHERTEXT(cAddPt, gAddPt);
    ASSERT_EQ_CIPHERTEXT(cSubPt, gSubPt);
    ASSERT_EQ_CIPHERTEXT(cMultPt, gMultPt);
}

TEST(OpenFHECompatTests, EvalAdjust) {

    auto cc = MakeSmallContext(6);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto c1 = cc->Encrypt(keys.publicKey, ptxt);

    auto runChain = [&](std::vector<Ciphertext<DCRTPoly>>& out) {
        auto c2 = cc->EvalMult(c1, c1);
        auto c3 = cc->EvalMult(c2, c2);
        auto c4 = cc->EvalMult(c3, c3);

        out.push_back(c2);
        out.push_back(c3);
        out.push_back(c4);
        out.push_back(cc->EvalAdd(c1, c3));
        out.push_back(cc->EvalAdd(c2, c4));
        out.push_back(cc->EvalSub(c4, c2));
        out.push_back(cc->EvalMult(c1, c4));
        out.push_back(cc->EvalMult(c2, c3));
        out.push_back(cc->EvalSquare(c1));
    };

    std::vector<Ciphertext<DCRTPoly>> cpu;
    runChain(cpu);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    std::vector<Ciphertext<DCRTPoly>> gpu;
    runChain(gpu);

    ASSERT_EQ(cpu.size(), gpu.size());
    for (size_t i = 0; i < cpu.size(); ++i) {
        std::cout << "adjust case " << i << ": ";
        ASSERT_EQ_CIPHERTEXT(cpu[i], gpu[i]);
    }
}

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

TEST(OpenFHECompatTests, EvalChebyshev) {

    std::function<double(double)> sigmoidFunc = sigmoid;

    for (auto tech : std::vector<ScalingTechnique>{ FIXEDMANUAL, FLEXIBLEAUTO, FLEXIBLEAUTOEXT, FIXEDAUTO }) {
        for (int d = 6; d < 200; ++d) {
            auto cc = MakeSmallContext(10, tech);
            auto keys = cc->KeyGen();
            cc->EvalMultKeyGen(keys.secretKey);

            auto coeffs = cc->GetChebyshevCoefficients(sigmoidFunc, -1.0, 2.0, d);

            std::vector<double> x = { 0.03, 0.06, 0.09, 0.12, 0.25, 0.37, 0.5, 0.62 };
            Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

            auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

            auto cCheb = cc->EvalChebyshevSeries(ctxt, coeffs, -1.0, 2.0);

            cc->SetDevices({ 0 });
            cc->LoadContext(keys.publicKey);

            auto gCheb = cc->EvalChebyshevSeries(ctxt, coeffs, -1.0, 2.0);

            std::cout << d << " " << tech << std::endl;

            {
                Plaintext r1;
                cc->Decrypt(keys.secretKey, cCheb, &r1);
                r1->SetLength(8);
                std::cout << r1 << std::endl;

                Plaintext r2;
                cc->Decrypt(keys.secretKey, gCheb, &r2);
                r2->SetLength(8);
                std::cout << r2 << std::endl;
                HipCheckErrorMod;
                ASSERT_ERROR_OK(r1, r2);
            }
            ASSERT_EQ_CIPHERTEXT(cCheb, gCheb);
        }
    }
}

TEST(OpenFHECompatTests, EvalChebyshevFixedManual) {
    auto cc = MakeSmallContext(10, FIXEDMANUAL);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> coeffs = { 0.15, 0.05, 0.2, -0.03, 0.11, 0.007, -0.05, 0.021, 0.09, -0.012, 0.033, 0.004, -0.026 };

    std::vector<double> x = { 0.03, 0.06, 0.09, 0.12, 0.25, 0.37, 0.5, 0.62 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cCheb = cc->EvalChebyshevSeries(ctxt, coeffs, -1.0, 1.0);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cCheb, &r1);
    r1->SetLength(8);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gCheb = cc->EvalChebyshevSeries(ctxt, coeffs, -1.0, 1.0);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, gCheb, &r2);
    r2->SetLength(8);

    ASSERT_ERROR_OK(r1, r2);

    ASSERT_EQ_CIPHERTEXT(cCheb, gCheb);
}

TEST(OpenFHECompatTests, EvalArithmeticFixedManual) {
    auto cc = MakeSmallContext(4, FIXEDMANUAL);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalAdd(ct1, ct2);
    auto cSub = cc->EvalSub(ct1, ct2);
    auto cNeg = cc->EvalNegate(ct1);
    auto cMult = cc->EvalMult(ct1, ct2);
    auto cResc = cc->Rescale(cMult);
    auto cSq = cc->EvalSquare(ct1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAdd = cc->EvalAdd(ct1, ct2);
    auto gSub = cc->EvalSub(ct1, ct2);
    auto gNeg = cc->EvalNegate(ct1);
    auto gMult = cc->EvalMult(ct1, ct2);
    auto gResc = cc->Rescale(gMult);
    auto gSq = cc->EvalSquare(ct1);

    ASSERT_EQ_CIPHERTEXT(cAdd, gAdd);
    ASSERT_EQ_CIPHERTEXT(cSub, gSub);
    ASSERT_EQ_CIPHERTEXT(cNeg, gNeg);
    ASSERT_EQ_CIPHERTEXT(cMult, gMult);
    ASSERT_EQ_CIPHERTEXT(cResc, gResc);
    ASSERT_EQ_CIPHERTEXT(cSq, gSq);
}

TEST(OpenFHECompatTests, EvalFastRotationHoisted) {

    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    std::vector<int32_t> indices = { 1, -2 };
    auto cRots = cc->EvalFastRotation(ctxt, indices, 2 * cc->GetRingDimension(), cc->EvalFastRotationPrecompute(ctxt));

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gRots = cc->EvalFastRotation(ctxt, indices, 2 * cc->GetRingDimension(), cc->EvalFastRotationPrecompute(ctxt));

    ASSERT_EQ(cRots.size(), gRots.size());
    for (size_t i = 0; i < cRots.size(); ++i) {
        std::cout << "rotation index " << indices[i] << ": ";
        ASSERT_EQ_CIPHERTEXT(cRots[i], gRots[i]);
    }
}

TEST(OpenFHECompatTests, EvalAddMany) {
    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<Ciphertext<DCRTPoly>> cts;
    for (int i = 0; i < 4; ++i) {
        Plaintext p = cc->MakeCKKSPackedPlaintext(x);
        cts.push_back(cc->Encrypt(keys.publicKey, p));
    }

    auto cSum = cc->EvalAddMany(cts);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gSum = cc->EvalAddMany(cts);

    ASSERT_EQ_CIPHERTEXT(cSum, gSum);
}

TEST(OpenFHECompatTests, EvalSwappedArgOrder) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);

    auto cAddPt = cc->EvalAdd(ptxt2, ct1);
    auto cAddSc = cc->EvalAdd(0.5, ct1);
    auto cSubPt = cc->EvalSub(ptxt2, ct1);
    auto cSubSc = cc->EvalSub(0.25, ct1);
    auto cMultPt = cc->EvalMult(ptxt2, ct1);
    auto cMultSc = cc->EvalMult(1.5, ct1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAddPt = cc->EvalAdd(ptxt2, ct1);
    auto gAddSc = cc->EvalAdd(0.5, ct1);
    auto gSubPt = cc->EvalSub(ptxt2, ct1);
    auto gSubSc = cc->EvalSub(0.25, ct1);
    auto gMultPt = cc->EvalMult(ptxt2, ct1);
    auto gMultSc = cc->EvalMult(1.5, ct1);

    ASSERT_EQ_CIPHERTEXT(cAddPt, gAddPt);
    ASSERT_EQ_CIPHERTEXT(cAddSc, gAddSc);
    ASSERT_EQ_CIPHERTEXT(cSubPt, gSubPt);
    ASSERT_EQ_CIPHERTEXT(cSubSc, gSubSc);
    ASSERT_EQ_CIPHERTEXT(cMultPt, gMultPt);
    ASSERT_EQ_CIPHERTEXT(cMultSc, gMultSc);
}

TEST(OpenFHECompatTests, EvalArithmeticInPlace) {
    auto cc = MakeSmallContext(5);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAddCt = ct1->Clone();
    cc->EvalAddInPlace(cAddCt, ct2);
    auto cAddPt = ct1->Clone();
    cc->EvalAddInPlace(cAddPt, ptxt2);
    auto cAddSc = ct1->Clone();
    cc->EvalAddInPlace(cAddSc, 0.5);
    auto cSubCt = ct1->Clone();
    cc->EvalSubInPlace(cSubCt, ct2);
    auto cSubSc = ct1->Clone();
    cc->EvalSubInPlace(cSubSc, 0.25);
    auto cSubScR = ct1->Clone();
    cc->EvalSubInPlace(0.25, cSubScR);
    auto cMultPt = ct1->Clone();
    cc->EvalMultInPlace(cMultPt, ptxt2);
    auto cMultSc = ct1->Clone();
    cc->EvalMultInPlace(cMultSc, 1.5);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAddCt = ct1->Clone();
    cc->EvalAddInPlace(gAddCt, ct2);
    auto gAddPt = ct1->Clone();
    cc->EvalAddInPlace(gAddPt, ptxt2);
    auto gAddSc = ct1->Clone();
    cc->EvalAddInPlace(gAddSc, 0.5);
    auto gSubCt = ct1->Clone();
    cc->EvalSubInPlace(gSubCt, ct2);
    auto gSubSc = ct1->Clone();
    cc->EvalSubInPlace(gSubSc, 0.25);
    auto gSubScR = ct1->Clone();
    cc->EvalSubInPlace(0.25, gSubScR);
    auto gMultPt = ct1->Clone();
    cc->EvalMultInPlace(gMultPt, ptxt2);
    auto gMultSc = ct1->Clone();
    cc->EvalMultInPlace(gMultSc, 1.5);

    ASSERT_EQ_CIPHERTEXT(cAddCt, gAddCt);
    ASSERT_EQ_CIPHERTEXT(cAddPt, gAddPt);
    ASSERT_EQ_CIPHERTEXT(cAddSc, gAddSc);
    ASSERT_EQ_CIPHERTEXT(cSubCt, gSubCt);
    ASSERT_EQ_CIPHERTEXT(cSubSc, gSubSc);
    ASSERT_EQ_CIPHERTEXT(cSubScR, gSubScR);
    ASSERT_EQ_CIPHERTEXT(cMultPt, gMultPt);
    ASSERT_EQ_CIPHERTEXT(cMultSc, gMultSc);
}

TEST(OpenFHECompatTests, EvalNegateSquareInPlace) {
    auto cc = MakeSmallContext(5);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cNeg = ctxt->Clone();
    cc->EvalNegateInPlace(cNeg);
    auto cSq = ctxt->Clone();
    cc->EvalSquareInPlace(cSq);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gNeg = ctxt->Clone();
    cc->EvalNegateInPlace(gNeg);
    auto gSq = ctxt->Clone();
    cc->EvalSquareInPlace(gSq);

    ASSERT_EQ_CIPHERTEXT(cNeg, gNeg);
    ASSERT_EQ_CIPHERTEXT(cSq, gSq);
}

TEST(OpenFHECompatTests, EvalMutableArguments) {
    auto cc = MakeSmallContext(5);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto runOps = [&](std::vector<Ciphertext<DCRTPoly>>& out) {
        {
            auto a = ct1->Clone();
            auto b = ct2->Clone();
            out.push_back(cc->EvalAddMutable(a, b));
        }
        {
            auto a = ct1->Clone();
            Plaintext p = cc->MakeCKKSPackedPlaintext(x2);
            out.push_back(cc->EvalAddMutable(a, p));
        }
        {
            auto a = ct1->Clone();
            Plaintext p = cc->MakeCKKSPackedPlaintext(x2);
            out.push_back(cc->EvalAddMutable(p, a));
        }
        {
            auto a = ct1->Clone();
            auto b = ct2->Clone();
            cc->EvalAddMutableInPlace(a, b);
            out.push_back(a);
        }
        {
            auto a = ct1->Clone();
            auto b = ct2->Clone();
            out.push_back(cc->EvalSubMutable(a, b));
        }
        {
            auto a = ct1->Clone();
            Plaintext p = cc->MakeCKKSPackedPlaintext(x2);
            out.push_back(cc->EvalSubMutable(p, a));
        }
        {
            auto a = ct1->Clone();
            auto b = ct2->Clone();
            cc->EvalSubMutableInPlace(a, b);
            out.push_back(a);
        }
        {
            auto a = ct1->Clone();
            auto b = ct2->Clone();
            out.push_back(cc->EvalMultMutable(a, b));
        }
        {
            auto a = ct1->Clone();
            Plaintext p = cc->MakeCKKSPackedPlaintext(x2);
            out.push_back(cc->EvalMultMutable(a, p));
        }
        {
            auto a = ct1->Clone();
            auto b = ct2->Clone();
            cc->EvalMultMutableInPlace(a, b);
            out.push_back(a);
        }
        {
            auto a = ct1->Clone();
            out.push_back(cc->EvalSquareMutable(a));
        }
    };

    std::vector<Ciphertext<DCRTPoly>> cpu;
    runOps(cpu);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    std::vector<Ciphertext<DCRTPoly>> gpu;
    runOps(gpu);

    ASSERT_EQ(cpu.size(), gpu.size());
    for (size_t i = 0; i < cpu.size(); ++i) {
        std::cout << "mutable case " << i << ": ";
        ASSERT_EQ_CIPHERTEXT(cpu[i], gpu[i]);
    }
}

TEST(OpenFHECompatTests, EvalAddManyInPlace) {
    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<Ciphertext<DCRTPoly>> cts;
    for (int i = 0; i < 4; ++i) {
        Plaintext p = cc->MakeCKKSPackedPlaintext(x);
        cts.push_back(cc->Encrypt(keys.publicKey, p));
    }

    auto deepCopy = [](const std::vector<Ciphertext<DCRTPoly>>& src) {
        std::vector<Ciphertext<DCRTPoly>> dst;
        dst.reserve(src.size());
        for (const auto& ct : src) {
            Ciphertext<DCRTPoly> copy = ct->Clone();
            copy->EnsureLazyCPUCopy();
            dst.push_back(copy);
        }
        return dst;
    };

    auto cSum = deepCopy(cts);
    cc->EvalAddManyInPlace(cSum);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gSum = deepCopy(cts);
    cc->EvalAddManyInPlace(gSum);

    ASSERT_EQ_CIPHERTEXT(cSum[0], gSum[0]);
}

TEST(OpenFHECompatTests, EvalRotateInPlace) {
    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cRot = ctxt->Clone();
    cc->EvalRotateInPlace(cRot, 1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gRot = ctxt->Clone();
    cc->EvalRotateInPlace(gRot, 1);

    ASSERT_EQ_CIPHERTEXT(cRot, gRot);
}

TEST(OpenFHECompatTests, EvalFastRotationExt) {
    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    std::vector<int32_t> indices = { 1, -2 };

    auto cExt1 = cc->EvalFastRotationExt(ctxt, 1, cc->EvalFastRotationPrecompute(ctxt), true);
    auto cExtM = cc->EvalFastRotationExt(ctxt, indices, cc->EvalFastRotationPrecompute(ctxt), true);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gExt1 = cc->EvalFastRotationExt(ctxt, 1, cc->EvalFastRotationPrecompute(ctxt), true);
    auto gExtM = cc->EvalFastRotationExt(ctxt, indices, cc->EvalFastRotationPrecompute(ctxt), true);

    ASSERT_EQ_CIPHERTEXT(cExt1, gExt1);

    ASSERT_EQ(cExtM.size(), gExtM.size());
    for (size_t i = 0; i < cExtM.size(); ++i) {
        std::cout << "ext rotation index " << indices[i] << ": ";
        ASSERT_EQ_CIPHERTEXT(cExtM[i], gExtM[i]);
    }
}

TEST(OpenFHECompatTests, EvalChebyshevSeriesInPlace) {
    auto cc = MakeSmallContext(10);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> coeffs = { 0.15, 0.05, 0.2, -0.03, 0.11, 0.007, -0.05, 0.021, 0.09, -0.012, 0.033, 0.004, -0.026 };

    std::vector<double> x = { 0.03, 0.06, 0.09, 0.12, 0.25, 0.37, 0.5, 0.62 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cCheb = ctxt->Clone();
    cc->EvalChebyshevSeriesInPlace(cCheb, coeffs, -1.0, 1.0);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gCheb = ctxt->Clone();
    cc->EvalChebyshevSeriesInPlace(gCheb, coeffs, -1.0, 1.0);

    ASSERT_EQ_CIPHERTEXT(cCheb, gCheb);
}

TEST(OpenFHECompatTests, RescaleInPlace) {
    auto cc = MakeSmallContext(4, FIXEDMANUAL);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cMult = cc->EvalMult(ct1, ct2);
    auto cResc = cMult->Clone();
    cc->RescaleInPlace(cResc);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gMult = cc->EvalMult(ct1, ct2);
    auto gResc = gMult->Clone();
    cc->RescaleInPlace(gResc);

    ASSERT_EQ_CIPHERTEXT(cResc, gResc);
}

TEST(OpenFHECompatTests, SetLevel) {
    auto cc = MakeSmallContext(5);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cLev = ctxt->Clone();
    cc->SetLevel(cLev, 2);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gLev = ctxt->Clone();
    cc->LoadCiphertext(gLev);
    cc->SetLevel(gLev, 2);

    ASSERT_EQ_CIPHERTEXT(cLev, gLev);
}

TEST(OpenFHECompatTests, EvalBootstrapInPlace) {
    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot = ctxt->Clone();
    cc->EvalBootstrapInPlace(cBoot);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gBoot = ctxt->Clone();
    cc->EvalBootstrapInPlace(gBoot);

    ASSERT_EQ_CIPHERTEXT(cBoot, gBoot);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, gBoot, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, AccumulateSumInPlace) {
    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    std::vector<int32_t> accIndices;
    for (uint32_t s = 1; s < batchSize; s *= PARTIAL_SUM_RADIX)
        for (uint32_t idx = s; idx < batchSize && idx < PARTIAL_SUM_RADIX * s; idx += s)
            accIndices.push_back(static_cast<int32_t>(idx));
    cc->EvalRotateKeyGen(keys.secretKey, accIndices);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cAcc = ctxt->Clone();
    cc->AccumulateSumInPlace(cAcc, batchSize, 1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAcc = ctxt->Clone();
    cc->AccumulateSumInPlace(gAcc, batchSize, 1);

    ASSERT_EQ_CIPHERTEXT(cAcc, gAcc);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cAcc, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, gAcc, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, AccumulateSumInPlaceStart) {
    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    int start = 2;
    std::vector<int32_t> accIndices;
    for (uint32_t s = static_cast<uint32_t>(start); s < batchSize; s *= PARTIAL_SUM_RADIX)
        for (uint32_t idx = s; idx < batchSize && idx < PARTIAL_SUM_RADIX * s; idx += s)
            accIndices.push_back(static_cast<int32_t>(idx));
    cc->EvalRotateKeyGen(keys.secretKey, accIndices);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cAcc = ctxt->Clone();
    cc->AccumulateSumInPlace(cAcc, batchSize, 1, start);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAcc = ctxt->Clone();
    cc->AccumulateSumInPlace(gAcc, batchSize, 1, start);

    ASSERT_EQ_CIPHERTEXT(cAcc, gAcc);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cAcc, &r1);
    r1->SetLength(batchSize);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, gAcc, &r2);
    r2->SetLength(batchSize);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, UnloadCiphertext) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cRef = cc->EvalAdd(ct1, ct2);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAdd = cc->EvalAdd(ct1, ct2);
    ASSERT_TRUE(gAdd->loaded);

    cc->UnloadCiphertext(gAdd);
    ASSERT_FALSE(gAdd->loaded);
    ASSERT_EQ(gAdd->gpu, 0u);

    const std::string fname = ::testing::TempDir() + "fideslib_unload_ct.bin";
    std::remove(fname.c_str());
    ASSERT_TRUE(fideslib::Serial::SerializeToFile(fname, gAdd, fideslib::SerType::BINARY));
    fideslib::Ciphertext<DCRTPoly> rt = std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(cc));
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(fname, rt, fideslib::SerType::BINARY));
    ASSERT_FALSE(rt->loaded);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, cRef, &r1);
    r1->SetLength(8);

    Plaintext r2;
    cc->Decrypt(keys.secretKey, rt, &r2);
    r2->SetLength(8);

    ASSERT_ERROR_OK(r1, r2);
}

TEST(OpenFHECompatTests, SerializeCiphertextExtended) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    std::vector<int32_t> indices = { 1, -2 };

    auto cExtM = cc->EvalFastRotationExt(ctxt, indices, cc->EvalFastRotationPrecompute(ctxt), true);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gExtM = cc->EvalFastRotationExt(ctxt, indices, nullptr, true);

    ASSERT_EQ_CIPHERTEXT(cExtM[0], gExtM[0]);

    cc->UnloadCiphertext(gExtM[0]);
    ASSERT_FALSE(gExtM[0]->loaded);

    const std::string fname = ::testing::TempDir() + "fideslib_ext_ct.bin";
    std::remove(fname.c_str());
    ASSERT_TRUE(fideslib::Serial::SerializeToFile(fname, gExtM[0], fideslib::SerType::BINARY));
    fideslib::Ciphertext<DCRTPoly> rt = std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(cc));
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(fname, rt, fideslib::SerType::BINARY));

    ASSERT_EQ_CIPHERTEXT(gExtM[0], rt);

    auto modDownExtended = [](const fideslib::CryptoContext<DCRTPoly>& cc,
                              fideslib::Ciphertext<DCRTPoly>& ct) {
        auto& rawCc = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(cc->cpu);
        auto& rawCt = std::any_cast<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct->cpu);
        auto down = rawCc->KeySwitchDown(rawCt);
        ct->cpu = std::make_any<lbcrypto::Ciphertext<lbcrypto::DCRTPoly>>(down);
    };
    modDownExtended(cc, gExtM[0]);
    modDownExtended(cc, rt);

    Plaintext rDirect;
    cc->Decrypt(keys.secretKey, gExtM[0], &rDirect);
    rDirect->SetLength(8);

    Plaintext rRT;
    cc->Decrypt(keys.secretKey, rt, &rRT);
    rRT->SetLength(8);

    ASSERT_ERROR_OK(rDirect, rRT);

    modDownExtended(cc, cExtM[0]);
    Plaintext rCPURef;
    cc->Decrypt(keys.secretKey, cExtM[0], &rCPURef);
    rCPURef->SetLength(8);
    ASSERT_ERROR_OK(rCPURef, rRT);
}

TEST(OpenFHECompatTests, CCParamsOptions) {
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(8);
    parameters.SetScalingModSize(50);
    parameters.SetBatchSize(8);
    parameters.SetRingDim(128);
    parameters.SetSecurityLevel(HEStd_NotSet);

    parameters.SetNumLargeDigits(3);
    parameters.SetFirstModSize(55);
    parameters.SetDigitSize(35);
    parameters.SetKeySwitchTechnique(HYBRID);
    auto& raw = std::any_cast<lbcrypto::CCParams<lbcrypto::CryptoContextCKKSRNS>&>(parameters.cpu);
    ASSERT_EQ(raw.GetNumLargeDigits(), 3u);
    ASSERT_EQ(raw.GetFirstModSize(), 55u);
    ASSERT_EQ(raw.GetDigitSize(), 35u);
    ASSERT_EQ(raw.GetKeySwitchTechnique(), lbcrypto::HYBRID);

    ASSERT_EQ(parameters.GetMultiplicativeDepth(), 8u);
    ASSERT_EQ(parameters.GetBatchSize(), 8u);

    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    ASSERT_EQ(parameters.GetSecretKeyDist(), UNIFORM_TERNARY);
    parameters.SetSecretKeyDist(SPARSE_TERNARY);
    ASSERT_EQ(parameters.GetSecretKeyDist(), SPARSE_TERNARY);
    parameters.SetSecretKeyDist(SPARSE_ENCAPSULATED);
    ASSERT_EQ(parameters.GetSecretKeyDist(), SPARSE_ENCAPSULATED);
    parameters.SetSecretKeyDist(GAUSSIAN);
    ASSERT_EQ(parameters.GetSecretKeyDist(), GAUSSIAN);

    ASSERT_EQ(parameters.GetCKKSDataType(), REAL);
    parameters.SetCKKSDataType(COMPLEX);
    ASSERT_EQ(parameters.GetCKKSDataType(), COMPLEX);
    parameters.SetCKKSDataType(REAL);
    ASSERT_EQ(parameters.GetCKKSDataType(), REAL);

    parameters.SetDevices(std::vector<int>{ 2, 3 });
    ASSERT_EQ(parameters.devices, (std::vector<int>{ 2, 3 }));

    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetDevices(std::vector<int>{});
    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);
    auto ct = cc->Encrypt(keys.publicKey, ptxt);
    Plaintext r;
    cc->Decrypt(keys.secretKey, ct, &r);
    r->SetLength(8);
    auto vals = r->GetRealPackedValue();
    for (size_t i = 0; i < vals.size(); ++i)
        EXPECT_NEAR(vals[i], x[i], 1e-3);
}

TEST(OpenFHECompatTests, ComplexDataType) {

    uint32_t batchSize = 8;
    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(6);
    parameters.SetScalingModSize(50);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetCKKSDataType(COMPLEX);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);
    ASSERT_EQ(parameters.GetCKKSDataType(), COMPLEX);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    std::vector<std::complex<double>> x = { { 0.25, 0.5 }, { 1.0, -1.0 }, { 0.0, 2.0 }, { 3.5, 0.25 }, { 4.0, 0.0 }, { 5.0, -2.0 }, { 6.0, 0.5 }, { 7.0, 1.5 } };

    Plaintext cp = cc->MakeCKKSPackedPlaintext(x);
    ASSERT_EQ(cp->GetSlots(), batchSize);
    auto cv = cp->GetCKKSPackedValue();
    ASSERT_EQ(cv.size(), (size_t)batchSize);
    for (size_t i = 0; i < cv.size(); ++i) {
        EXPECT_NEAR(cv[i].real(), x[i].real(), 1e-3);
        EXPECT_NEAR(cv[i].imag(), x[i].imag(), 1e-3);
    }

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto ct = cc->Encrypt(keys.publicKey, cp);
    auto ct2 = cc->EvalMult(ct, ct);

    Plaintext r;
    cc->Decrypt(keys.secretKey, ct2, &r);
    r->SetLength(batchSize);
    auto rv = r->GetCKKSPackedValue();
    for (size_t i = 0; i < rv.size(); ++i) {
        std::complex<double> expected = x[i] * x[i];
        EXPECT_NEAR(rv[i].real(), expected.real(), 1e-2);
        EXPECT_NEAR(rv[i].imag(), expected.imag(), 1e-2);
    }
}

TEST(OpenFHECompatTests, ComplexBootstrap) {

    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetCKKSDataType(COMPLEX);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    uint32_t numSlots = batchSize;

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, numSlots, 0);
    cc->EvalBootstrapKeyGen(keys.secretKey, numSlots);

    std::vector<std::complex<double>> x = { { 0.25, 0.5 }, { 1.0, -1.0 }, { 0.0, 2.0 }, { 3.5, 0.25 }, { 4.0, 0.0 }, { 5.0, -2.0 }, { 6.0, 0.5 }, { 7.0, 1.5 } };

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, multDepth - 1, nullptr, numSlots);
    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto cBoot1 = cc->EvalBootstrap(ctxt);
    Plaintext r1;
    cc->Decrypt(keys.secretKey, cBoot1, &r1);
    r1->SetLength(batchSize);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto cBoot2 = cc->EvalBootstrap(ctxt);
    Plaintext r2;
    cc->Decrypt(keys.secretKey, cBoot2, &r2);
    r2->SetLength(batchSize);

    auto v1 = r1->GetCKKSPackedValue();
    auto v2 = r2->GetCKKSPackedValue();
    ASSERT_EQ(v1.size(), v2.size());
    for (size_t i = 0; i < v1.size(); ++i) {
        EXPECT_NEAR(v1[i].real(), v2[i].real(), 1e-2);
        EXPECT_NEAR(v1[i].imag(), v2[i].imag(), 1e-2);
    }
}

TEST(OpenFHECompatTests, CiphertextAccessors) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };
    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    ASSERT_EQ(ct1->GetEncodingType(), lbcrypto::CKKS_PACKED_ENCODING);
    ASSERT_EQ(ct1->GetSlots(), 8u);
    ASSERT_GT(ct1->GetScalingFactor(), 0.0);
    const size_t cpuLevel = ct1->GetLevel();
    ASSERT_TRUE(ct1->GetNoiseScaleDeg() == 1 || ct1->GetNoiseScaleDeg() == 2);

    ct1->SetSlots(4);
    ASSERT_EQ(ct1->GetSlots(), 4u);
    ct1->SetSlots(8);
    ASSERT_EQ(ct1->GetSlots(), 8u);

    Ciphertext<DCRTPoly> copy = std::make_shared<CiphertextImpl<DCRTPoly>>(ct1);
    ASSERT_EQ_CIPHERTEXT(copy, ct1);

    auto cSum = ct1 + ct2;
    ASSERT_EQ_CIPHERTEXT(cSum, cc->EvalAdd(ct1, ct2));
    ASSERT_TRUE(*ct1 == *ct1);
    ASSERT_FALSE(*ct1 != *ct1);
    auto s1 = cc->EvalAdd(ct1, ct2);
    auto s2 = cc->EvalAdd(ct1, ct2);
    ASSERT_TRUE(*s1 == *s2);
    ASSERT_FALSE(*s1 != *s2);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto gct2 = cc->Encrypt(keys.publicKey, ptxt2);
    ASSERT_TRUE(gct1->loaded);

    ASSERT_EQ(gct1->GetEncodingType(), lbcrypto::CKKS_PACKED_ENCODING);
    ASSERT_EQ(gct1->GetSlots(), 8u);
    ASSERT_GT(gct1->GetScalingFactor(), 0.0);
    EXPECT_NEAR(gct1->GetScalingFactor(), ct1->GetScalingFactor(), 1e-3 * ct1->GetScalingFactor());
    ASSERT_EQ(gct1->GetLevel(), cpuLevel);

    gct1->SetSlots(4);
    ASSERT_EQ(gct1->GetSlots(), 4u);
    gct1->SetSlots(8);

    auto gSum = gct1 + gct2;
    ASSERT_EQ_CIPHERTEXT(gSum, cc->EvalAdd(gct1, gct2));
    ASSERT_TRUE(*gct1 == *gct1);
    auto gs1 = cc->EvalAdd(gct1, gct2);
    auto gs2 = cc->EvalAdd(gct1, gct2);
    ASSERT_TRUE(*gs1 == *gs2);
    ASSERT_FALSE(*gs1 != *gs2);
}

TEST(OpenFHECompatTests, PlaintextAccessors) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, 2);

    ASSERT_EQ(ptxt->GetLevel(), 2u);
    ASSERT_EQ(ptxt->GetSlots(), 8u);
    auto real = ptxt->GetRealPackedValue();
    for (size_t i = 0; i < real.size(); ++i)
        EXPECT_NEAR(real[i], x[i], 1e-3);
    auto cplx = ptxt->GetCKKSPackedValue();
    for (size_t i = 0; i < cplx.size(); ++i) {
        EXPECT_NEAR(cplx[i].real(), x[i], 1e-3);
        EXPECT_NEAR(cplx[i].imag(), 0.0, 1e-3);
    }

    ptxt->SetSlots(4);
    ASSERT_EQ(ptxt->GetSlots(), 4u);
    ptxt->SetSlots(8);

    std::ostringstream os;
    os << *ptxt;
    ASSERT_FALSE(os.str().empty());

    Plaintext p2 = cc->MakeCKKSPackedPlaintext(x, 1, 2);
    ASSERT_TRUE(*ptxt == *p2);
    ASSERT_FALSE(*ptxt != *p2);
    std::vector<double> other = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    Plaintext p3 = cc->MakeCKKSPackedPlaintext(other, 1, 2);
    ASSERT_FALSE(*ptxt == *p3);
    ASSERT_TRUE(*ptxt != *p3);

    std::vector<std::complex<double>> cx = { {0.25, 0.5}, {1.0, -1.0}, {0.0, 2.0}, {3.5, 0.25}, {4.0, 0.0}, {5.0, -2.0}, {6.0, 0.5}, {7.0, 1.5} };
    Plaintext cplt = cc->MakeCKKSPackedPlaintext(cx);
    ASSERT_EQ(cplt->GetSlots(), 8u);
    auto cv = cplt->GetCKKSPackedValue();
    ASSERT_EQ(cv.size(), 8u);
    for (size_t i = 0; i < cv.size(); ++i) {
        EXPECT_NEAR(cv[i].real(), cx[i].real(), 1e-3);
        EXPECT_NEAR(cv[i].imag(), 0.0, 1e-3);
    }
}

TEST(OpenFHECompatTests, EncryptSecretKey) {

    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    auto c1 = cc->Encrypt(ptxt, keys.secretKey);
    auto c2 = cc->Encrypt(keys.secretKey, ptxt);

    Plaintext r1;
    cc->Decrypt(keys.secretKey, c1, &r1);
    r1->SetLength(8);
    Plaintext r2;
    cc->Decrypt(keys.secretKey, c2, &r2);
    r2->SetLength(8);

    ASSERT_ERROR_OK(r1, r2);
    auto vals = r1->GetRealPackedValue();
    for (size_t i = 0; i < vals.size(); ++i)
        EXPECT_NEAR(vals[i], x[i], 1e-3);
}

TEST(OpenFHECompatTests, ContextSettings) {
    auto cc = MakeSmallContext(4);
    EXPECT_EQ(cc->GetCyclotomicOrder(), 2u * cc->GetRingDimension());

    cc->Synchronize();

    cc->SetAutoLoadPlaintexts(true);
    cc->SetAutoLoadCiphertexts(true);
    ASSERT_TRUE(cc->auto_load_plaintexts);
    ASSERT_TRUE(cc->auto_load_ciphertexts);

    auto keys = cc->KeyGen();
    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);
    cc->Synchronize();

    EXPECT_THROW(cc->SetDevices(std::vector<int>{ 1 }), lbcrypto::OpenFHEException);

    Plaintext apt = cc->MakeCKKSPackedPlaintext(x);
    ASSERT_TRUE(apt->loaded);

    auto c1 = cc->Encrypt(keys.publicKey, ptxt);
    ASSERT_TRUE(c1->loaded);

    cc->SetAutoLoadCiphertexts(false);
    ASSERT_FALSE(cc->auto_load_ciphertexts);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt);
    ASSERT_FALSE(c2->loaded);
}

TEST(OpenFHECompatTests, GetPreScaleFactor) {

    uint32_t multDepth = 25;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetSecretKeyDist(UNIFORM_TERNARY);
    parameters.SetScalingTechnique(FLEXIBLEAUTO);
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(1 << 12);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);
    cc->Enable(ADVANCEDSHE);
    cc->Enable(FHE);

    auto keys = cc->KeyGen();
    std::vector<uint32_t> levelBudget = { 3, 3 };
    cc->EvalBootstrapSetup(levelBudget, { 0, 0 }, batchSize, 0);

    cc->EvalBootstrapKeyGen(keys.secretKey, batchSize);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    const double f1 = cc->GetPreScaleFactor(batchSize);
    const double f2 = cc->GetPreScaleFactor(batchSize);
    ASSERT_TRUE(std::isfinite(f1));
    ASSERT_EQ(f1, f2);
}

TEST(OpenFHECompatTests, KeySerialization) {

    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    auto& rawCc = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(cc->cpu);
    auto& rawSk = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(keys.secretKey->pimpl);
    const std::string keyTag = rawSk->GetKeyTag();

    std::ostringstream multOs;
    ASSERT_TRUE(cc->SerializeEvalMultKey(multOs, SerType::BINARY, keyTag));
    std::ostringstream autoOs;
    ASSERT_TRUE(cc->SerializeEvalAutomorphismKey(autoOs, SerType::BINARY, keyTag));

    std::ostringstream multOsJ;
    ASSERT_TRUE(cc->SerializeEvalMultKey(multOsJ, SerType::JSON, keyTag));
    std::ostringstream autoOsJ;
    ASSERT_TRUE(cc->SerializeEvalAutomorphismKey(autoOsJ, SerType::JSON, keyTag));

    CCParams<CryptoContextCKKSRNS> dflt;
    CryptoContext<DCRTPoly> cc2 = GenCryptoContext(dflt);

    rawCc->ClearEvalMultKeys(keyTag);
    rawCc->ClearEvalAutomorphismKeys(keyTag);
    std::istringstream multIs(multOs.str());
    ASSERT_TRUE(cc2->DeserializeEvalMultKey(multIs, SerType::BINARY));
    std::istringstream autoIs(autoOs.str());
    ASSERT_TRUE(cc2->DeserializeEvalAutomorphismKey(autoIs, SerType::BINARY));

    rawCc->ClearEvalMultKeys(keyTag);
    rawCc->ClearEvalAutomorphismKeys(keyTag);
    std::istringstream multIsJ(multOsJ.str());
    ASSERT_TRUE(cc2->DeserializeEvalMultKey(multIsJ, SerType::JSON));
    std::istringstream autoIsJ(autoOsJ.str());
    ASSERT_TRUE(cc2->DeserializeEvalAutomorphismKey(autoIsJ, SerType::JSON));
}

TEST(OpenFHECompatTests, SerialRoundTrip) {

    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);
    auto cRef = cc->Encrypt(keys.publicKey, ptxt);

    Plaintext rRef;
    cc->Decrypt(keys.secretKey, cRef, &rRef);
    rRef->SetLength(8);

    const std::string dir = ::testing::TempDir();
    const std::string ctxFile = dir + "fideslib_ser-ctx.bin";
    const std::string pkFile = dir + "fideslib_ser-pk.bin";
    const std::string skFile = dir + "fideslib_ser-sk.bin";
    const std::string ctxFileJ = dir + "fideslib_ser-ctx.json";
    const std::string pkFileJ = dir + "fideslib_ser-pk.json";
    const std::string skFileJ = dir + "fideslib_ser-sk.json";
    for (const auto& f : { ctxFile, pkFile, skFile, ctxFileJ, pkFileJ, skFileJ })
        std::remove(f.c_str());
    for (const auto& f : { ctxFile + ".dev", pkFile + ".dev", skFile + ".dev", ctxFileJ + ".dev", pkFileJ + ".dev", skFileJ + ".dev" })
        std::remove(f.c_str());

    ASSERT_TRUE(fideslib::Serial::SerializeToFile(ctxFile, cc, fideslib::SerType::BINARY));
    ASSERT_TRUE(fideslib::Serial::SerializeToFile(pkFile, keys.publicKey, fideslib::SerType::BINARY));
    ASSERT_TRUE(fideslib::Serial::SerializeToFile(skFile, keys.secretKey, fideslib::SerType::BINARY));

    fideslib::CryptoContext<DCRTPoly> cc2;
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(ctxFile, cc2, fideslib::SerType::BINARY));
    fideslib::PublicKey<DCRTPoly> pk2;
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(pkFile, pk2, fideslib::SerType::BINARY));
    fideslib::PrivateKey<DCRTPoly> sk2;
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(skFile, sk2, fideslib::SerType::BINARY));

    Plaintext pt2 = cc2->MakeCKKSPackedPlaintext(x);
    auto c2 = cc2->Encrypt(pk2, pt2);
    Plaintext r2;
    cc2->Decrypt(sk2, c2, &r2);
    r2->SetLength(8);
    ASSERT_ERROR_OK(rRef, r2);

    ASSERT_TRUE(fideslib::Serial::SerializeToFile(ctxFileJ, cc, fideslib::SerType::JSON));
    ASSERT_TRUE(fideslib::Serial::SerializeToFile(pkFileJ, keys.publicKey, fideslib::SerType::JSON));
    ASSERT_TRUE(fideslib::Serial::SerializeToFile(skFileJ, keys.secretKey, fideslib::SerType::JSON));

    fideslib::CryptoContext<DCRTPoly> cc3;
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(ctxFileJ, cc3, fideslib::SerType::JSON));
    fideslib::PublicKey<DCRTPoly> pk3;
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(pkFileJ, pk3, fideslib::SerType::JSON));
    fideslib::PrivateKey<DCRTPoly> sk3;
    ASSERT_TRUE(fideslib::Serial::DeserializeFromFile(skFileJ, sk3, fideslib::SerType::JSON));
    ASSERT_TRUE(cc3 != nullptr);
    ASSERT_TRUE(pk3 != nullptr);
    ASSERT_TRUE(sk3 != nullptr);

    Plaintext pt3 = cc3->MakeCKKSPackedPlaintext(x);
    auto c3 = cc3->Encrypt(pk3, pt3);
    Plaintext r3;
    cc3->Decrypt(sk3, c3, &r3);
    r3->SetLength(8);
    ASSERT_ERROR_OK(rRef, r3);
}

TEST(OpenFHECompatTests, ConvolutionTransform) {

    const uint32_t multDepth = 4;
    const uint32_t scaleModSize = 50;
    const uint32_t batchSize = 16;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);
    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    const std::vector<int> taps = { -3, -1, 3 };
    const int bStep = 3;
    const int gStep = 2;
    const int rowSize = bStep * gStep;
    const int stride = 1;

    cc->EvalRotateKeyGen(keys.secretKey, { -3, -2, -1, 1, 2, 3, 4, 5 });

    auto convRots = cc->GetConvolutionTransformRotationIndices(rowSize, bStep, stride, static_cast<uint32_t>(gStep));
    ASSERT_EQ(convRots, (std::vector<int>{ 1 }));

    std::vector<double> x;
    for (int i = 0; i < static_cast<int>(batchSize); ++i)
        x.push_back(static_cast<double>(i + 1) * 0.25);

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);
    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    const double w[rowSize] = { 0.5, 0.25, 0.75, 0.1, 0.9, 0.4 };
    std::vector<Plaintext> masks;
    for (int i = 0; i < rowSize; ++i)
        masks.push_back(cc->MakeCKKSPackedPlaintext(std::vector<double>(batchSize, w[i])));

    auto accA = cc->EvalMult(cc->EvalRotate(ctxt, taps[0]), masks[0]);
    accA = cc->EvalAdd(accA, cc->EvalMult(cc->EvalRotate(ctxt, taps[1]), masks[1]));
    accA = cc->EvalAdd(accA, cc->EvalMult(cc->EvalRotate(ctxt, taps[2]), masks[2]));
    auto accB = cc->EvalMult(cc->EvalRotate(ctxt, taps[0]), masks[3]);
    accB = cc->EvalAdd(accB, cc->EvalMult(cc->EvalRotate(ctxt, taps[1]), masks[4]));
    accB = cc->EvalAdd(accB, cc->EvalMult(cc->EvalRotate(ctxt, taps[2]), masks[5]));
    accA = cc->EvalRotate(accA, (gStep - 0) * stride);
    accB = cc->EvalRotate(accB, (gStep - 1) * stride);
    auto cRef = cc->EvalAdd(accA, accB);

    Plaintext rRef;
    cc->Decrypt(keys.secretKey, cRef, &rRef);
    rRef->SetLength(batchSize);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gConv = ctxt->Clone();
    cc->ConvolutionTransformInPlace(gConv, gStep, bStep, masks, taps, stride, rowSize);

    Plaintext rConv;
    cc->Decrypt(keys.secretKey, gConv, &rConv);
    rConv->SetLength(batchSize);

    auto rvRef = rRef->GetRealPackedValue();
    auto rvConv = rConv->GetRealPackedValue();
    ASSERT_EQ(rvRef.size(), rvConv.size());
    double convMaxErr = 0.0;
    for (size_t i = 0; i < rvRef.size(); ++i)
        convMaxErr = std::max(convMaxErr, std::abs(rvConv[i] - rvRef[i]));
    std::cout << "ConvolutionTransform max error: " << convMaxErr << std::endl;
    ASSERT_LT(convMaxErr, 1e-9);

    const int mrs = 1;
    const int sBStep = 3;
    const int sRowSize = sBStep;
    const std::vector<int> sTaps = { 1, 3, 5 };

    auto ctMul = cc->EvalMult(ctxt, ctxt);
    std::vector<Plaintext> sMasks;
    for (int i = 0; i < sRowSize; ++i)
        sMasks.push_back(cc->MakeCKKSPackedPlaintext(std::vector<double>(batchSize, 0.1 * (i + 1)), 1, 2, nullptr, batchSize));

    auto gSpec = ctMul->Clone();
    cc->SpecialConvolutionTransformInPlace(gSpec, 1, sBStep, sMasks, sMasks[0], sTaps, stride, mrs, sRowSize);
    auto gSpec2 = ctMul->Clone();
    cc->SpecialConvolutionTransformInPlace(gSpec2, 1, sBStep, sMasks, sMasks[0], sTaps, stride, mrs, sRowSize);

    Plaintext rSpec, rSpec2;
    cc->Decrypt(keys.secretKey, gSpec, &rSpec);
    rSpec->SetLength(batchSize);
    cc->Decrypt(keys.secretKey, gSpec2, &rSpec2);
    rSpec2->SetLength(batchSize);

    auto sv1 = rSpec->GetRealPackedValue();
    auto sv2 = rSpec2->GetRealPackedValue();
    ASSERT_EQ(sv1.size(), sv2.size());
    for (size_t i = 0; i < sv1.size(); ++i) {
        ASSERT_TRUE(std::isfinite(sv1[i]));
        EXPECT_NEAR(sv1[i], sv2[i], 1e-9);
    }
}

TEST(OpenFHECompatTests, AccumulateSumInPlaceStartOffset) {

    uint32_t multDepth = 2;
    uint32_t scaleModSize = 50;
    uint32_t batchSize = 8;

    CCParams<CryptoContextCKKSRNS> parameters;
    parameters.SetMultiplicativeDepth(multDepth);
    parameters.SetScalingModSize(scaleModSize);
    parameters.SetBatchSize(batchSize);
    parameters.SetSecurityLevel(HEStd_NotSet);
    parameters.SetRingDim(128);
    parameters.SetPlaintextAutoload(false);
    parameters.SetCiphertextAutoload(true);

    CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

    cc->Enable(PKE);
    cc->Enable(KEYSWITCH);
    cc->Enable(LEVELEDSHE);

    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 2, 4, 6 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);
    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);

    auto makeChain = [&](std::initializer_list<int32_t> rots) {
        Ciphertext<DCRTPoly> acc = ctxt->Clone();
        for (auto r : rots)
            acc = cc->EvalAdd(acc, cc->EvalRotate(ctxt, r));
        return acc;
    };
    auto cFullRef = makeChain({ 2, 4, 6 });

    auto cAcc = ctxt->Clone();
    cc->AccumulateSumInPlace(cAcc, batchSize, 1, 2);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAcc = ctxt->Clone();
    cc->AccumulateSumInPlace(gAcc, batchSize, 1, 2);

    Plaintext rc, rg, rcF;
    cc->Decrypt(keys.secretKey, cAcc, &rc);
    rc->SetLength(batchSize);
    cc->Decrypt(keys.secretKey, gAcc, &rg);
    rg->SetLength(batchSize);
    cc->Decrypt(keys.secretKey, cFullRef, &rcF);
    rcF->SetLength(batchSize);

    ASSERT_ERROR_OK(rcF, rc);
    ASSERT_ERROR_OK(rcF, rg);
    ASSERT_ERROR_OK(rc, rg);
}

TEST(OpenFHECompatTests, ApiNullContextThrows) {

    CryptoContext<DCRTPoly> nullCtx;
    EXPECT_THROW(std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(nullCtx)), lbcrypto::OpenFHEException);
    CryptoContext<DCRTPoly> nullCtx2;
    EXPECT_THROW(std::make_shared<PlaintextImpl>(std::move(nullCtx2)), lbcrypto::OpenFHEException);
}

TEST(OpenFHECompatTests, EvalSwappedInPlaceOverloads) {
    auto cc = MakeSmallContext(5);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);

    auto cAddPtL = ct1->Clone();
    cc->EvalAddInPlace(ptxt2, cAddPtL);
    auto cAddScL = ct1->Clone();
    cc->EvalAddInPlace(0.5, cAddScL);
    auto cSubPt = cc->EvalSubMutable(ct1, ptxt2);
    auto cMultScL = ct1->Clone();
    cc->EvalMultInPlace(1.5, cMultScL);
    auto cMultPtL = cc->EvalMultMutable(ptxt2, ct1);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto gAddPtL = ct1->Clone();
    cc->EvalAddInPlace(ptxt2, gAddPtL);
    auto gAddScL = ct1->Clone();
    cc->EvalAddInPlace(0.5, gAddScL);
    auto gSubPt = cc->EvalSubMutable(ct1, ptxt2);
    auto gMultScL = ct1->Clone();
    cc->EvalMultInPlace(1.5, gMultScL);
    auto gMultPtL = cc->EvalMultMutable(ptxt2, ct1);

    ASSERT_EQ_CIPHERTEXT(cAddPtL, gAddPtL);
    ASSERT_EQ_CIPHERTEXT(cAddScL, gAddScL);
    ASSERT_EQ_CIPHERTEXT(cSubPt, gSubPt);
    ASSERT_EQ_CIPHERTEXT(cMultScL, gMultScL);
    ASSERT_EQ_CIPHERTEXT(cMultPtL, gMultPtL);
}

TEST(OpenFHECompatTests, ApiErrorBranches) {
    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    auto ccA = MakeSmallContext(2);
    auto ccB = MakeSmallContext(2);
    auto keysA = ccA->KeyGen();
    auto keysB = ccB->KeyGen();
    ccA->EvalMultKeyGen(keysA.secretKey);
    Plaintext ptA = ccA->MakeCKKSPackedPlaintext(x);
    Plaintext ptB = ccB->MakeCKKSPackedPlaintext(x);
    auto ctA = ccA->Encrypt(keysA.publicKey, ptA);
    auto ctB = ccB->Encrypt(keysB.publicKey, ptB);
    EXPECT_THROW(ctA + ctB, lbcrypto::OpenFHEException);

    auto cc = MakeSmallContext(2);
    auto keys = cc->KeyGen();
    EXPECT_THROW(cc->GetPreScaleFactor(8), lbcrypto::OpenFHEException);

    Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x);
    auto ctxt = cc->Encrypt(keys.publicKey, ptxt);
    EXPECT_THROW(cc->Decrypt(keys.secretKey, ctxt, nullptr), lbcrypto::OpenFHEException);

    PlaintextImpl empty;
    ASSERT_EQ(empty.GetLevel(), 0u);
    ASSERT_EQ(empty.GetSlots(), 0u);
    ASSERT_EQ(empty.GetLogPrecision(), 0.0);
    ASSERT_TRUE(empty.GetCKKSPackedValue().empty());
    ASSERT_TRUE(empty.GetRealPackedValue().empty());
    std::ostringstream osEmpty;
    osEmpty << empty;
    ASSERT_EQ(osEmpty.str(), "Empty Plaintext");
    ASSERT_FALSE(*ptxt == empty);
    ASSERT_TRUE(*ptxt != empty);

    Plaintext nullPt;
    std::ostringstream osNull;
    osNull << nullPt;
    ASSERT_EQ(osNull.str(), "Empty Plaintext");

    const SerType bad = static_cast<SerType>(99);
    const std::string badFile = ::testing::TempDir() + "fideslib_bad-ser.bin";
    const std::string ctFile = ::testing::TempDir() + "fideslib_err-ct.bin";
    std::remove(badFile.c_str());
    std::remove(ctFile.c_str());

    ASSERT_FALSE(fideslib::Serial::SerializeToFile(badFile, cc, bad));
    ASSERT_FALSE(fideslib::Serial::SerializeToFile(badFile, keys.publicKey, bad));
    ASSERT_FALSE(fideslib::Serial::SerializeToFile(badFile, keys.secretKey, bad));
    fideslib::CryptoContext<DCRTPoly> ccOut;
    ASSERT_FALSE(fideslib::Serial::DeserializeFromFile(badFile, ccOut, bad));
    fideslib::PublicKey<DCRTPoly> pkOut;
    ASSERT_FALSE(fideslib::Serial::DeserializeFromFile(badFile, pkOut, bad));
    fideslib::PrivateKey<DCRTPoly> skOut;
    ASSERT_FALSE(fideslib::Serial::DeserializeFromFile(badFile, skOut, bad));

    fideslib::Ciphertext<DCRTPoly> nullCt;
    EXPECT_THROW(fideslib::Serial::SerializeToFile(badFile, nullCt, fideslib::SerType::BINARY), lbcrypto::OpenFHEException);

    ASSERT_TRUE(fideslib::Serial::SerializeToFile(ctFile, ctxt, fideslib::SerType::BINARY));
    EXPECT_THROW(fideslib::Serial::DeserializeFromFile(ctFile, nullCt, fideslib::SerType::BINARY), lbcrypto::OpenFHEException);
    fideslib::Ciphertext<DCRTPoly> sink = std::make_shared<CiphertextImpl<DCRTPoly>>(std::move(cc));
    ASSERT_FALSE(fideslib::Serial::DeserializeFromFile(ctFile, sink, bad));

    std::ostringstream osKey;
    std::istringstream isKey;
    EXPECT_THROW(ccA->SerializeEvalMultKey(osKey, bad), lbcrypto::OpenFHEException);
    EXPECT_THROW(ccA->SerializeEvalAutomorphismKey(osKey, bad), lbcrypto::OpenFHEException);
    EXPECT_THROW(ccA->DeserializeEvalMultKey(isKey, bad), lbcrypto::OpenFHEException);
    EXPECT_THROW(ccA->DeserializeEvalAutomorphismKey(isKey, bad), lbcrypto::OpenFHEException);
}

TEST(OpenFHECompatTests, CiphertextAdjustMatrix) {

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    for (auto tech : { FLEXIBLEAUTO, FIXEDAUTO }) {
        auto cc = MakeSmallContext(6, tech);
        auto keys = cc->KeyGen();
        cc->EvalMultKeyGen(keys.secretKey);

        Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
        Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
        auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

        auto runOps = [&](std::vector<Ciphertext<DCRTPoly>>& out) {
            auto cMult = cc->EvalMult(ct1, ct2);
            auto cResc = cc->Rescale(cMult);

            out.push_back(cc->EvalAdd(ct1, ct2));
            out.push_back(cc->EvalAdd(cMult, ct1));
            out.push_back(cc->EvalSub(cMult, ct1));
            out.push_back(cc->EvalAdd(cResc, cMult));
            out.push_back(cc->EvalSub(cMult, cResc));
            out.push_back(cc->EvalAdd(cMult, ptxt2));
            out.push_back(cc->EvalSub(cMult, ptxt2));

            auto a = ct1->Clone();
            cc->EvalAddInPlace(a, cMult);
            out.push_back(a);
            auto s = ct1->Clone();
            cc->EvalSubMutableInPlace(s, cMult);
            out.push_back(s);
            auto p = ct1->Clone();
            cc->EvalAddInPlace(p, ptxt2);
            out.push_back(p);
        };

        std::vector<Ciphertext<DCRTPoly>> cpu;
        runOps(cpu);

        cc->SetDevices({ 0 });
        cc->LoadContext(keys.publicKey);

        std::vector<Ciphertext<DCRTPoly>> gpu;
        runOps(gpu);

        ASSERT_EQ(cpu.size(), gpu.size());
        for (size_t i = 0; i < cpu.size(); ++i) {
            std::cout << tech << " adjust case " << i << ": ";
            ASSERT_EQ_CIPHERTEXT(cpu[i], gpu[i]);
        }
    }
}

TEST(OpenFHECompatTests, ContextParamSweep) {

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    int ran = 0;
    for (auto tech : { FIXEDMANUAL, FIXEDAUTO, FLEXIBLEAUTO, FLEXIBLEAUTOEXT }) {
        for (uint32_t dnum : { 1u, 2u, 3u }) {
            CCParams<CryptoContextCKKSRNS> p;
            p.SetSecretKeyDist(UNIFORM_TERNARY);
            p.SetScalingTechnique(tech);
            p.SetMultiplicativeDepth(4);
            p.SetScalingModSize(50);
            p.SetBatchSize(8);
            p.SetSecurityLevel(HEStd_NotSet);
            p.SetRingDim(128);
            p.SetNumLargeDigits(dnum);
            p.SetPlaintextAutoload(false);
            p.SetCiphertextAutoload(true);

            CryptoContext<DCRTPoly> cc;
            try {
                cc = GenCryptoContext(p);
            } catch (const std::exception&) {
                continue;
            }
            cc->Enable(PKE);
            cc->Enable(KEYSWITCH);
            cc->Enable(LEVELEDSHE);

            auto keys = cc->KeyGen();
            cc->EvalMultKeyGen(keys.secretKey);

            Plaintext pt = cc->MakeCKKSPackedPlaintext(x);
            auto ct = cc->Encrypt(keys.publicKey, pt);
            auto cAdd = cc->EvalAdd(ct, ct);
            auto cRes = cc->Rescale(cc->EvalMult(ct, ct));

            Plaintext rAddC, rResC;
            cc->Decrypt(keys.secretKey, cAdd, &rAddC);
            rAddC->SetLength(8);
            cc->Decrypt(keys.secretKey, cRes, &rResC);
            rResC->SetLength(8);

            cc->SetDevices({ 0 });
            cc->LoadContext(keys.publicKey);

            auto gct = cc->Encrypt(keys.publicKey, pt);
            auto gAdd = cc->EvalAdd(gct, gct);
            auto gRes = cc->Rescale(cc->EvalMult(gct, gct));

            Plaintext rAddG, rResG;
            cc->Decrypt(keys.secretKey, gAdd, &rAddG);
            rAddG->SetLength(8);
            cc->Decrypt(keys.secretKey, gRes, &rResG);
            rResG->SetLength(8);

            std::cout << "ContextParamSweep tech=" << tech << " dnum=" << dnum << std::endl;

            for (const auto& [c, g] : { std::pair{ rAddC, rAddG }, std::pair{ rResC, rResG } })
                for (size_t i = 0; i < x.size(); ++i)
                    ASSERT_NEAR(c->GetRealPackedValue()[i], g->GetRealPackedValue()[i], 1e-8);

            ran++;
        }
    }
    std::cout << "ContextParamSweep ran " << ran << " configurations" << std::endl;
    ASSERT_GT(ran, 0);
}

TEST(OpenFHECompatTests, BootstrapPrecomputationGuard) {

    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);
    EXPECT_THROW(cc->GetPreScaleFactor(8), std::runtime_error);
}

TEST(OpenFHECompatTests, CiphertextPrimitives) {
    auto cc = MakeSmallContext(4);
    auto keys = cc->KeyGen();
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };
    Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    auto ct1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto ct2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto refAdd = cc->EvalAdd(ct1, ct2);
    auto refSub = cc->EvalSub(ct1, ct2);
    auto refAddPt = cc->EvalAdd(ct1, ptxt2);
    auto refAddScalar = cc->EvalAdd(ct1, 0.5);
    auto refMult = cc->EvalMult(ct1, ct2);
    auto refMultScalar = cc->EvalMult(ct1, 1.5);
    auto refMultPt = cc->EvalMult(ct1, ptxt2);

    cc->SetDevices({ 0 });
    cc->LoadContext(keys.publicKey);

    auto& gpuCtx = std::any_cast<FIDESlib::CKKS::Context&>(cc->gpu);
    auto& rawCc = std::any_cast<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>&>(cc->cpu);
    const auto& rawSk = std::any_cast<const lbcrypto::PrivateKey<lbcrypto::DCRTPoly>&>(keys.secretKey->pimpl);
    const auto& rawCt1 = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct1->cpu);
    const auto& rawCt2 = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ct2->cpu);
    const auto& rawPt1 = std::any_cast<const lbcrypto::Plaintext&>(ptxt1->cpu);
    const auto& rawPt2 = std::any_cast<const lbcrypto::Plaintext&>(ptxt2->cpu);

    auto mkCt = [&](const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& rc) {
        return FIDESlib::CKKS::Ciphertext(gpuCtx, FIDESlib::CKKS::GetRawCipherText(rawCc, rc));
    };
    auto mkPt = [&](const lbcrypto::Plaintext& rp) {
        return FIDESlib::CKKS::Plaintext(gpuCtx, FIDESlib::CKKS::GetRawPlainText(rawCc, rp));
    };

    auto maxDiff = [&](const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& a,
                       const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>& b) {
        lbcrypto::Plaintext pa, pb;
        rawCc->Decrypt(rawSk, a, &pa);
        pa->SetLength(8);
        rawCc->Decrypt(rawSk, b, &pb);
        pb->SetLength(8);
        auto va = pa->GetRealPackedValue();
        auto vb = pb->GetRealPackedValue();
        double m = 0.0;
        for (size_t i = 0; i < va.size() && i < vb.size(); ++i)
            m = std::max(m, std::abs(va[i] - vb[i]));
        return m;
    };

    auto check = [&](const char* name, FIDESlib::CKKS::Ciphertext& g, const Ciphertext<DCRTPoly>& ref) {
        FIDESlib::CKKS::RawCipherText rr;
        g.store(rr);

        const auto& rawRef = std::any_cast<const lbcrypto::Ciphertext<lbcrypto::DCRTPoly>&>(ref->cpu);
        lbcrypto::Ciphertext<lbcrypto::DCRTPoly> rawOut = rawRef->Clone();
        FIDESlib::CKKS::GetOpenFHECipherText(rawOut, rr);
        double d = maxDiff(rawOut, rawRef);
        std::cout << "primitive " << name << " max error " << d << std::endl;
        ASSERT_LT(d, 1e-9);
    };

    {
        auto g = mkCt(rawCt1);
        auto a = mkCt(rawCt1);
        auto b = mkCt(rawCt2);
        g.add(a, b);
        check("add(a,b)", g, refAdd);
    }
    {
        auto g = mkCt(rawCt1);
        auto a = mkCt(rawCt1);
        auto b = mkCt(rawCt2);
        g.sub(a, b);
        check("sub(a,b)", g, refSub);
    }
    {
        auto g = mkCt(rawCt1);
        auto a = mkCt(rawCt1);
        auto b = mkCt(rawCt2);
        g.addMutable(a, b);
        check("addMutable(a,b)", g, refAdd);
    }
    {
        auto g = mkCt(rawCt1);
        auto a = mkCt(rawCt1);
        auto b = mkCt(rawCt2);
        g.subMutable(a, b);
        check("subMutable(a,b)", g, refSub);
    }
    {
        auto g = mkCt(rawCt1);
        auto a = mkCt(rawCt1);
        auto pt = mkPt(rawPt2);
        g.addPt(a, pt);
        check("addPt(a,pt)", g, refAddPt);
    }
    {
        auto g = mkCt(rawCt1);
        auto a = mkCt(rawCt1);
        auto pt = mkPt(rawPt2);
        g.addPtMutable(a, pt);
        check("addPtMutable(a,pt)", g, refAddPt);
    }
    {
        auto g = mkCt(rawCt1);
        auto b = mkCt(rawCt1);
        g.addScalar(b, 0.5);
        check("addScalar(b,c)", g, refAddScalar);
    }
    {
        auto g = mkCt(rawCt1);
        auto b = mkCt(rawCt1);
        g.multScalar(b, 1.5);
        check("multScalar(b,c)", g, refMultScalar);
    }
    {
        auto g = mkCt(rawCt1);
        auto b = mkCt(rawCt1);
        auto c = mkCt(rawCt2);
        g.mult(b, c);
        check("mult(b,c)", g, refMult);
    }
    {
        auto g = mkCt(rawCt1);
        auto b = mkCt(rawCt1);
        auto c = mkCt(rawCt2);
        g.multMutable(b, c);
        check("multMutable(b,c)", g, refMult);
    }
    {
        auto g = mkCt(rawCt1);
        auto c = mkCt(rawCt1);
        auto pt = mkPt(rawPt2);
        g.multPt(c, pt);
        check("multPt(c,pt)", g, refMultPt);
    }
    {
        auto g = mkCt(rawCt1);
        auto c = mkCt(rawCt1);
        auto pt = mkPt(rawPt2);
        g.multPtMutable(c, pt);
        check("multPtMutable(c,pt)", g, refMultPt);
    }
}

}
