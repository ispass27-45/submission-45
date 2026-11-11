#include <openfhe.h>
#undef duration
#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/KeySwitchingKey.cuh"
#include "CKKS/Limb.cuh"
#include "CKKS/Plaintext.cuh"
#include "CKKS/openfhe-interface/RawCiphertext.cuh"
#include "ConstantsGPU.cuh"
#include "Math.cuh"
#include "ParametrizedTest.cuh"
#include "cpuNTT.hpp"
#include "cpuNTT_nega.hpp"
#include <CKKS/AccumulateBroadcast.cuh>
#include <gtest/gtest.h>
#include <iomanip>

#include "CKKS/ApproxModEval.cuh"
#include "CKKS/Bootstrap.cuh"
#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/CoeffsToSlots.cuh"
#include "CKKS/openfhe-interface/ParameterSwitch.cuh"

namespace FIDESlib::Testing {
class OpenFHEInterfaceTest : public GeneralParametrizedTest {};

TEST_P(OpenFHEInterfaceTest, ExtractContextShowAdd) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, c2);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct2(cc_, raw2);

    GPUct1.add(GPUct2);
    FIDESlib::CKKS::RawCipherText raw_res1;
    GPUct1.store(raw_res1);
    auto cResGPU(c3);

    GetOpenFHECipherText(cResGPU, raw_res1);
    lbcrypto::Plaintext resultGPU;
    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalAdd(c1, c2);
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Add:\n";
    std::cout << "Result " << result;

    std::cout << "Result GPU " << resultGPU;

    ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

    FIDESlib::CKKS::RawPlainText rawpt = FIDESlib::CKKS::GetRawPlainText(cc, ptxt1);

    auto cAddPt = cc->EvalAdd(cAdd, ptxt1);
    cc->Decrypt(keys.secretKey, cAddPt, &result);

    FIDESlib::CKKS::Plaintext GPUpt1(cc_, rawpt);
    GPUct1.addPt(GPUpt1);
    GPUct1.store(raw_res1);

    GetOpenFHECipherText(cResGPU, raw_res1);
    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

    std::cout << "AddPt:\n";
    std::cout << "Result " << result;

    std::cout << "Result GPU " << resultGPU;

    ASSERT_EQ_CIPHERTEXT(cAddPt, cResGPU);
}

TEST_P(OpenFHEInterfaceTest, ExtractContextPtAutomorph) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, c2);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct2(cc_, raw2);

    GPUct1.add(GPUct2);
    FIDESlib::CKKS::RawCipherText raw_res1;
    GPUct1.store(raw_res1);
    auto cResGPU(c3);

    GetOpenFHECipherText(cResGPU, raw_res1);
    lbcrypto::Plaintext resultGPU;
    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalAdd(c1, c2);
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Add:\n";
    std::cout << "Result " << result;

    std::cout << "Result GPU " << resultGPU;

    ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

    FIDESlib::CKKS::RawPlainText rawpt = FIDESlib::CKKS::GetRawPlainText(cc, ptxt1);

    auto cAddPt = cc->EvalAdd(cAdd, ptxt1);
    cc->Decrypt(keys.secretKey, cAddPt, &result);

    FIDESlib::CKKS::Plaintext GPUpt1(cc_, rawpt);
    GPUpt1.automorph(1);
    GPUct1.addPt(GPUpt1);
    GPUct1.store(raw_res1);

    GetOpenFHECipherText(cResGPU, raw_res1);
    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

    std::cout << "AddPt:\n";
    std::cout << "Result " << result;

    std::cout << "Result GPU " << resultGPU;
}

TEST_P(OpenFHEInterfaceTest, ExtractContextCreateSwitch) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->GetEncodingParams()->SetBatchSize(8);

    auto cc_switch = CKKS::createSwitchableContextBasedOnContext(cc, 1, 1, cc->GetRingDimension() / 2);

    auto [swtch, sk_sparse] = CKKS::createContextSwitchingKeys(cc, cc_switch, keys, 32);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    FIDESlib::CKKS::RawParams raw_param2 = FIDESlib::CKKS::GetRawParams(cc_switch);
    FIDESlib::CKKS::Context cc_switch_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param2), devices);

    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetKeySwitchKey(swtch.first);
    FIDESlib::CKKS::KeySwitchingKey ksk_atob(cc_switch_);
    ksk_atob.Initialize(rawKskEval);

    FIDESlib::CKKS::RawKeySwitchKey rawKskEval2 = FIDESlib::CKKS::GetKeySwitchKey(swtch.second);
    FIDESlib::CKKS::KeySwitchingKey ksk_btoa(cc_);
    ksk_btoa.Initialize(rawKskEval2);

    CKKS::AddSecretSwitchingKey(std::move(ksk_atob), std::move(ksk_btoa));

    auto& atob = CKKS::GetSecretSwitchingKey(cc_, cc_switch_, keys.publicKey->GetKeyTag());
    auto& btoa = CKKS::GetSecretSwitchingKey(cc_switch_, cc_, keys.publicKey->GetKeyTag());

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

    FIDESlib::CKKS::Ciphertext GPUct_switched(cc_switch_);

    {
        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c1);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;
    }

    if (GPUct1.NoiseLevel == 2)
        GPUct1.rescaleInternal();
    GPUct1.dropToLevel(cc_switch_->L - cc_switch_->rescaleTechnique == CKKS::FLEXIBLEAUTOEXT);

    GPUct_switched.reinterpretContext(GPUct1);

    GPUct_switched.keySwitch(atob);

    if (0) {
        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct_switched.store(raw_res1);
        auto cResGPU(c1);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc_switch->Decrypt(sk_sparse, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;
    }

    GPUct_switched.add(GPUct_switched);

    GPUct1.reinterpretContext(GPUct_switched);

    GPUct1.keySwitch(btoa);

    {
        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c1);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;
    }
}

TEST_P(OpenFHEInterfaceTest, ScalarAdd) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

    FIDESlib::CKKS::Ciphertext GPUct2(cc_, raw1);

    GPUct1.addScalar(2.0);
    GPUct2.addScalar(-2.0);
    FIDESlib::CKKS::RawCipherText raw_res1;
    GPUct1.store(raw_res1);
    auto cResGPU(c3);

    GetOpenFHECipherText(cResGPU, raw_res1);
    lbcrypto::Plaintext resultGPU;
    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalAdd(c1, 2.0);

    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Add:\n";
    std::cout << "Result " << result;

    std::cout << "Result GPU " << resultGPU;

    auto cSub = cc->EvalAdd(c1, -2.0);

    cc->Decrypt(keys.secretKey, cSub, &result);

    FIDESlib::CKKS::RawCipherText raw_res2;
    GPUct2.store(raw_res2);
    auto cResGPU2 = c3->Clone();
    GetOpenFHECipherText(cResGPU2, raw_res2);
    lbcrypto::Plaintext resultGPU2;
    cc->Decrypt(keys.secretKey, cResGPU2, &resultGPU2);
    std::cout << "Sub:\n";
    std::cout << "Result " << result;

    std::cout << "Result GPU " << resultGPU2;

    ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);
    ASSERT_EQ_CIPHERTEXT(cSub, cResGPU2);
}

TEST_P(OpenFHEInterfaceTest, ExtractContextRunNTT) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);

    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawPlainText raw2 = FIDESlib::CKKS::GetRawPlainText(cc, ptxt2);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct2(cc_, raw1);
    FIDESlib::CKKS::Plaintext GPUpt2(cc_, raw2);

    c1->GetElements().at(0)  .SwitchFormat();

    GPUct1.c0.INTT<ALGO_NATIVE>(1, false);

    FIDESlib::CKKS::RawCipherText raw_res1;
    GPUct1.store(raw_res1);
    auto cResGPU(c3);
    GetOpenFHECipherText(cResGPU, raw_res1);

    ASSERT_EQ_CIPHERTEXT(c1, cResGPU);

}

TEST_P(OpenFHEInterfaceTest, ExtractContextShowPtMult) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);

    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::Global& host_global = *FIDESlib::CKKS::GetCurrentContext()->precom.globals;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawPlainText raw2 = FIDESlib::CKKS::GetRawPlainText(cc, ptxt2);

    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct2_(cc_, raw1);
    FIDESlib::CKKS::Plaintext GPUpt2(cc_, raw2);

    auto cMultNoRes = cc->EvalMult(c1, ptxt2);

    lbcrypto::Plaintext result;
    cc->Decrypt(keys.secretKey, cMultNoRes, &result);

    std::cout << "MultPt:\n";
    std::cout << "Result " << result;

    lbcrypto::Ciphertext<lbcrypto::DCRTPoly> cMult;
    if (GPUcc.rescaleTechnique == CKKS::FIXEDMANUAL) {
        cMult = cc->Rescale(cMultNoRes);
    } else {
        cMult = cc->EvalMult(cMultNoRes, ptxt2);
    }

    cc->Decrypt(keys.secretKey, cMult, &result);

    std::cout << "MultPt:\n";
    std::cout << "Result " << result;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());
        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        FIDESlib::CKKS::Ciphertext GPUct2(cc_);
        GPUct1.copy(GPUct1_);
        GPUct2.copy(GPUct2_);

        GPUct1.multPt(GPUpt2, false);
        GPUct2.multPt(GPUpt2, true);
        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU(c3->Clone());
            GetOpenFHECipherText(cResGPU, raw_res1);
            lbcrypto::Plaintext resultGPU;

            ASSERT_EQ_CIPHERTEXT(cResGPU, cMultNoRes);
            cc->RescaleInPlace(cResGPU);
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

            std::cout << "Result GPU with OpenFHE rescale " << resultGPU;
        }

        if (GPUcc.rescaleTechnique == CKKS::FIXEDMANUAL) {
            GPUct1.rescaleInternal();
        } else {
            GPUct1.multPt(GPUpt2, false);
            GPUct2.multPt(GPUpt2, false);
        }

        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU(c3->Clone());
            GetOpenFHECipherText(cResGPU, raw_res1);

            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU with rescale " << resultGPU;
            ASSERT_EQ_CIPHERTEXT(cMult, cResGPU);
            {
                const auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(cc->GetCryptoParameters());
                for (int i = 0; i < GPUcc.L; ++i) {
                    for (int j = 0; j <= GPUcc.L; ++j) {
                        if (i < j) {
                            ASSERT_EQ(host_global.q_inv[j][i], cryptoParams->GetqlInvModq(GPUcc.L - j)[i]);
                        }
                    }
                }
            }

            FIDESlib::CKKS::RawCipherText raw_res2;
            GPUct2.store(raw_res2);
            auto cResGPU2(c3->Clone());
            GetOpenFHECipherText(cResGPU2, raw_res2);

            lbcrypto::Plaintext resultGPU2;
            cc->Decrypt(keys.secretKey, cResGPU2, &resultGPU2);

            std::cout << "Result GPU with fused ptmult" << resultGPU2;

            ASSERT_EQ_CIPHERTEXT(cMult, cResGPU2);
        }
    }
}

TEST_P(OpenFHEInterfaceTest, InitializeOpenFHE) {

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalMultKeyGen(keys.secretKey);

    cc->EvalRotateKeyGen(keys.secretKey, { 1, -2 });

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 5.0, 4.0, 3.0, 2.0, 1.0, 0.75, 0.5, 0.25 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalAdd(c1, c2);
    lbcrypto::Plaintext result;
    std::cout.precision(8);
    std::cout << std::endl << "Results of homomorphic computations: " << std::endl;

    cc->Decrypt(keys.secretKey, cAdd, &result);
    result->SetLength(generalTestParams.batchSize);
    std::cout << "x1 = " << result;
    std::cout << "Estimated precision in bits: " << result->GetLogPrecision() << std::endl;
}

#if MODRAISE_WITH_P0
lbcrypto::Plaintext
encodeExt(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& cc, const std::vector<double>& value, size_t noiseScaleDeg, uint32_t L, uint32_t K, int slots) {

    uint32_t M = cc->GetCyclotomicOrder();
    const auto cryptoParams = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(cc->GetCryptoParameters());

    lbcrypto::ILDCRTParams<lbcrypto::DCRTPoly::Integer> elementParams = *(cryptoParams->GetElementParams());

    uint32_t towersToDrop = 0;

    if (L != 0) {
        towersToDrop = elementParams.GetParams().size() - L - 1;
    }
    for (uint32_t i = 0; i < towersToDrop; i++) {
        elementParams.PopLastParam();
    }

    auto paramsQ = elementParams.GetParams();
    uint32_t sizeQ = paramsQ.size();
    auto paramsP = cryptoParams->GetParamsP()->GetParams();
    {
        uint32_t towersToDrop = 0;
        if (K != 0) {
            towersToDrop = paramsP.size() - K;
        }
        for (uint32_t i = 0; i < towersToDrop; i++) {
            paramsP.pop_back();
        }
    }
    uint32_t sizeP = paramsP.size();
    std::vector<NativeInteger> moduli(sizeQ + sizeP);
    std::vector<NativeInteger> roots(sizeQ + sizeP);
    for (size_t i = 0; i < sizeQ; i++) {
        moduli[i] = paramsQ[i]->GetModulus();
        roots[i] = paramsQ[i]->GetRootOfUnity();
    }

    for (size_t i = 0; i < sizeP; i++) {
        moduli[sizeQ + i] = paramsP[i]->GetModulus();
        roots[sizeQ + i] = paramsP[i]->GetRootOfUnity();
    }

    auto elementParamsPtr = std::make_shared<lbcrypto::ILDCRTParams<lbcrypto::DCRTPoly::Integer>>(M, moduli, roots);

    std::vector<std::complex<double>> v;
    std::ranges::transform(value, std::back_inserter(v), [](double r) { return std::complex<double>(r, 0); });

    return std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE)
        ->MakeAuxPlaintext(*cc, elementParamsPtr, v, noiseScaleDeg, towersToDrop, slots

        );
}

TEST_P(OpenFHEInterfaceTest, Rescale) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    if constexpr (MODRAISE_WITH_P0) {

        lbcrypto::Plaintext ptxt1 = encodeExt(cc, x1, 2, 0, 1, 8);
        lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        lbcrypto::Plaintext result;

        cc->Decrypt(keys.secretKey, c1, &result);
        std::cout << "Result " << result;

        GPUct1.rescaleInternal();

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
    }

    for (int i = 0; i < GPUcc.L; ++i) {

        lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 2, i);
        lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        lbcrypto::Plaintext result;
        auto cAdd = cc->Rescale(c1);
        cc->Decrypt(keys.secretKey, cAdd, &result);
        std::cout << "Result " << result;

        GPUct1.rescaleInternal();

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}
#endif

TEST_P(OpenFHEInterfaceTest, MultScalar) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, 0);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt1);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalMult(c1, std::pow((double)2.0, (double)-7.0));

    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Mult:\n";
    std::cout << "Result " << result;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);

        GPUct1.multScalar(std::pow((double)2.0, (double)-7.0), false);

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEInterfaceTest, Mult) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, 0);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2, 1, 0);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    lbcrypto::Plaintext result;

    auto cAdd = cc->EvalMult(c1, c2);

    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Mult:\n";
    std::cout << "Result " << result;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);

    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;
    {
        FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
        FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
        kskEval.Initialize(rawKskEval);
        GPUcc.AddEvalKey(std::move(kskEval));
    }

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, c2);
    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct2_(cc_, raw2);

    for (int batch : FIDESlib::Testing::batch_configs) {

        for (bool moddown : { 0, 1 }) {
            fideslibParams.batch = batch;
            std::cout << "Batch " << batch << std::endl;
            GPUcc.batch = batch;
            HIP_CHECK(hipDeviceSynchronize());

            FIDESlib::CKKS::Ciphertext GPUct1(cc_);
            GPUct1.copy(GPUct1_);

            GPUct1.mult(GPUct2_, false, moddown);

            if (!moddown)
                GPUct1.modDown();

            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU(c3);

            HipCheckErrorMod;
            GetOpenFHECipherText(cResGPU, raw_res1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

            std::cout << "Result GPU " << resultGPU;

            HipCheckErrorMod;
            ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

            HipCheckErrorMod;
        }
    }
}

TEST_P(OpenFHEInterfaceTest, MultRepeat) {
    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, 0);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(std::vector<double>{ 0.0 });
    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);
    auto cMult = cc->EvalMult(c1, c2);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    {
        FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
        FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
        kskEval.Initialize(rawKskEval);
        cc_->AddEvalKey(std::move(kskEval));
    }
    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, FIDESlib::CKKS::GetRawCipherText(cc, c1));
    FIDESlib::CKKS::Ciphertext GPUct2_(cc_, FIDESlib::CKKS::GetRawCipherText(cc, c2));
    {
        FIDESlib::CKKS::Ciphertext GPUct1(cc_, FIDESlib::CKKS::GetRawCipherText(cc, c1));
        for (int rep = 0; rep < 5; ++rep)
            GPUct1.mult(GPUct2_, false);
        HipCheckErrorMod;
    }

    for (int rep = 0; rep < 3; ++rep) {
        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);
        GPUct1.mult(GPUct2_, false);

        FIDESlib::CKKS::RawCipherText raw_res;
        GPUct1.store(raw_res);
        auto cResGPU(c3);
        GetOpenFHECipherText(cResGPU, raw_res);
        ASSERT_EQ_CIPHERTEXT(cMult, cResGPU);
    }
}

__global__ void spin_(int n) {
    for (int i = 0; i < n; ++i)
        __builtin_amdgcn_s_sleep(127);
}

TEST_P(OpenFHEInterfaceTest, OpsOrderOperands) {
    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, { 1 });

    std::vector<double> x = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    lbcrypto::Plaintext ptxt = cc->MakeCKKSPackedPlaintext(x, 1, 0);
    auto c1 = cc->Encrypt(keys.publicKey, ptxt);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt);
    auto cMult = cc->EvalMult(c1, c2);
    auto cSquare = cc->EvalMult(c1, c1);
    auto cRotate = cc->EvalRotate(c1, 1);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;
    {
        FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
        FIDESlib::CKKS::RawKeySwitchKey raw = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
        kskEval.Initialize(raw);
        GPUcc.AddEvalKey(std::move(kskEval));
    }
    {
        FIDESlib::CKKS::KeySwitchingKey kskRot(cc_);
        FIDESlib::CKKS::RawKeySwitchKey raw = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 1, cc);
        kskRot.Initialize(raw);
        GPUcc.AddRotationKey(1, std::move(kskRot));
    }
    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, c2);

    using CT = FIDESlib::CKKS::Ciphertext;
    using Pick = std::function<std::vector<FIDESlib::CKKS::RNSPoly*>(CT&, CT&)>;
    auto check = [&](const char* name, const std::function<void(CT&, CT&)>& op, const Pick& hold, const Pick& busy, decltype(c1)& expect) {
        SCOPED_TRACE(name);
        for (int round = 0; round < 3; ++round) {
            CT a(cc_, raw1);
            CT b(cc_, raw2);
            HIP_CHECK(hipDeviceSynchronize());
            int dev;
            HIP_CHECK(hipGetDevice(&dev));
            for (auto* p : hold(a, b))
                for (auto& part : p->GPU) {
                    HIP_CHECK(hipSetDevice(part.device));
                    spin_<<<1, 1, 0, part.s.ptr()>>>(20000);
                    HIP_CHECK(hipGetLastError());
                }
            HIP_CHECK(hipSetDevice(dev));
            op(a, b);
            if (round > 0)
                for (auto* p : busy(a, b))
                    for (auto& part : p->GPU)
                        ASSERT_EQ(hipStreamQuery(part.s.handle()), hipErrorNotReady);
            HIP_CHECK(hipDeviceSynchronize());

            FIDESlib::CKKS::RawCipherText raw_res;
            a.store(raw_res);
            auto cResGPU(expect);
            GetOpenFHECipherText(cResGPU, raw_res);
            HipCheckErrorMod;
            ASSERT_EQ_CIPHERTEXT(expect, cResGPU);
        }
    };
    const Pick aBoth = [](CT& a, CT&) { return std::vector<FIDESlib::CKKS::RNSPoly*>{ &a.c0, &a.c1 }; };
    const Pick bBoth = [](CT&, CT& b) { return std::vector<FIDESlib::CKKS::RNSPoly*>{ &b.c0, &b.c1 }; };
    const Pick a0 = [](CT& a, CT&) { return std::vector<FIDESlib::CKKS::RNSPoly*>{ &a.c0 }; };
    const Pick a1 = [](CT& a, CT&) { return std::vector<FIDESlib::CKKS::RNSPoly*>{ &a.c1 }; };

    check("mult, b after", [](CT& a, CT& b) { a.mult(b, false); }, aBoth, bBoth, cMult);
    check("mult, a after", [](CT& a, CT& b) { a.mult(b, false); }, bBoth, aBoth, cMult);
    check("mult by itself", [](CT& a, CT&) { a.mult(a, false); }, a0, a1, cSquare);
    check("square", [](CT& a, CT&) { a.square(false); }, a0, a1, cSquare);
    check("rotate", [](CT& a, CT&) { a.rotate(1, true); }, a0, a1, cRotate);
}

TEST_P(OpenFHEInterfaceTest, Square) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);
    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalSquare(c1);

    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Mult:\n";
    std::cout << "Result " << result;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);

    kskEval.Initialize(rawKskEval);
    cc_->AddEvalKey(std::move(kskEval));

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);
        GPUct1.square(false);
        HIP_CHECK(hipDeviceSynchronize());

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEInterfaceTest, MultRescale) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, c2);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct2(cc_, raw2);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalMult(c1, c2);
    cc->RescaleInPlace(cAdd);
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Mult:\n";
    std::cout << "Result " << result;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);

    kskEval.Initialize(rawKskEval);
    cc_->AddEvalKey(std::move(kskEval));

    GPUct1.mult(GPUct2, true);

    FIDESlib::CKKS::RawCipherText raw_res1;
    GPUct1.store(raw_res1);
    auto cResGPU(c3);

    GetOpenFHECipherText(cResGPU, raw_res1);
    lbcrypto::Plaintext resultGPU;
    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

    std::cout << "Result GPU " << resultGPU;

    ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, Rotate) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalRotateKeyGen(keys.secretKey, { 1 });

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

    lbcrypto::Plaintext result;
    auto cAdd = cc->EvalRotate(c1, 1);

    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Rotate:\n";
    std::cout << "Result " << result;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);

    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 1, cc);

    kskEval.Initialize(rawKskEval);
    GPUcc.AddRotationKey(1, std::move(kskEval));

    GPUct1.rotate(1, true);

    FIDESlib::CKKS::RawCipherText raw_res1;
    GPUct1.store(raw_res1);
    auto cResGPU(c3);

    GetOpenFHECipherText(cResGPU, raw_res1);
    lbcrypto::Plaintext resultGPU;

    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
    ASSERT_ERROR_OK(result, resultGPU);
    ASSERT_EQ_CIPHERTEXT(cResGPU, cAdd);

    std::cout << "Result GPU " << resultGPU;

    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, Conjugate) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalRotateKeyGen(keys.secretKey, { 1 });

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x3 = { 0.0 };

    auto FHE = std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE);
    auto conjKey = FHE->ConjugateKeyGen(keys.secretKey);
    auto& evalKeyMap = cc->GetEvalAutomorphismKeyMap(keys.publicKey->GetKeyTag());
    evalKeyMap[GPUcc.N * 2 - 1] = conjKey;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetConjugateKeySwitchKey(keys.publicKey);
    kskEval.Initialize(rawKskEval);
    FIDESlib::CKKS::Ciphertext GPUct2(cc_);
    GPUcc.AddRotationKey(2 * GPUcc.N - 1, std::move(kskEval));

    for (int i = 0; i <= GPUcc.L; ++i) {

        lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, i);
        lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        lbcrypto::Plaintext result;

        auto conj = FHE->Conjugate(c1, evalKeyMap);

        GPUct2.conjugate(GPUct1);

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct2.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;

        cc->Decrypt(keys.secretKey, conj, &result);
        std::cout << "Rotate:\n";
        std::cout << "Result " << result;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;

        ASSERT_ERROR_OK(result, resultGPU);
        ASSERT_EQ_CIPHERTEXT(cResGPU, conj);

        HipCheckErrorMod;
    }
    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, HoistedRotate) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalRotateKeyGen(keys.secretKey, { 1, 2, 3, 4 });

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto r1 = cc->Encrypt(keys.publicKey, ptxt3);
    auto r2 = cc->Encrypt(keys.publicKey, ptxt3);
    auto r3 = cc->Encrypt(keys.publicKey, ptxt3);
    auto r4 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

    FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, r1);
    FIDESlib::CKKS::Ciphertext GPUr1(cc_, raw2);
    FIDESlib::CKKS::Ciphertext GPUr2(cc_, raw2);
    FIDESlib::CKKS::Ciphertext GPUr3(cc_, raw2);
    FIDESlib::CKKS::Ciphertext GPUr4(cc_, raw2);

    lbcrypto::Plaintext result;
    auto cpu_r1 = cc->EvalRotate(c1, 1);
    auto cpu_r2 = cc->EvalRotate(c1, 2);
    auto cpu_r3 = cc->EvalRotate(c1, 3);
    auto cpu_r4 = cc->EvalRotate(c1, 4);

    std::cout << "Rotate:\n";
    cc->Decrypt(keys.secretKey, cpu_r1, &result);
    std::cout << "Result " << result;
    cc->Decrypt(keys.secretKey, cpu_r2, &result);
    std::cout << "Result " << result;
    cc->Decrypt(keys.secretKey, cpu_r3, &result);
    std::cout << "Result " << result;
    cc->Decrypt(keys.secretKey, cpu_r4, &result);
    std::cout << "Result " << result;

    FIDESlib::CKKS::KeySwitchingKey kskRot1(cc_);
    FIDESlib::CKKS::KeySwitchingKey kskRot2(cc_);
    FIDESlib::CKKS::KeySwitchingKey kskRot3(cc_);
    FIDESlib::CKKS::KeySwitchingKey kskRot4(cc_);

    FIDESlib::CKKS::RawKeySwitchKey rawkskRot1 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 1, cc);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot2 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 2, cc);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot3 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 3, cc);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot4 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 4, cc);

    kskRot1.Initialize(rawkskRot1);
    kskRot2.Initialize(rawkskRot2);
    kskRot3.Initialize(rawkskRot3);
    kskRot4.Initialize(rawkskRot4);

    GPUcc.AddRotationKey(1, std::move(kskRot1));
    GPUcc.AddRotationKey(2, std::move(kskRot2));
    GPUcc.AddRotationKey(3, std::move(kskRot3));
    GPUcc.AddRotationKey(4, std::move(kskRot4));

    for (int i = 0; i < 2; ++i) {
        GPUct1.rotate_hoisted({ 1, 2, 3, 4 }, { &GPUr1, &GPUr2, &GPUr3, &GPUr4 }, false);
    }

    FIDESlib::CKKS::RawCipherText raw_res1;

    auto cResGPU(c1);
    lbcrypto::Plaintext resultGPU;

    GPUr1.store(raw_res1);
    GetOpenFHECipherText(cResGPU, raw_res1);

    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
    std::cout << "Result GPU " << resultGPU;
    cc->Decrypt(keys.secretKey, cpu_r1, &result);
    ASSERT_ERROR_OK(resultGPU, result)
    ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r1);

    GPUr2.store(raw_res1);
    GetOpenFHECipherText(cResGPU, raw_res1);

    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
    std::cout << "Result GPU " << resultGPU;
    cc->Decrypt(keys.secretKey, cpu_r2, &result);
    ASSERT_ERROR_OK(resultGPU, result)
    ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r2);

    GPUr3.store(raw_res1);
    GetOpenFHECipherText(cResGPU, raw_res1);

    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
    std::cout << "Result GPU " << resultGPU;
    cc->Decrypt(keys.secretKey, cpu_r3, &result);
    ASSERT_ERROR_OK(resultGPU, result)
    ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r3);

    GPUr4.store(raw_res1);
    GetOpenFHECipherText(cResGPU, raw_res1);

    cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
    std::cout << "Result GPU " << resultGPU;
    cc->Decrypt(keys.secretKey, cpu_r4, &result);
    ASSERT_ERROR_OK(resultGPU, result)
    ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r4);

    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, ExtractContextShowPtMultAllLevels) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);

    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 4.0, 2, 1.33333333, 1.0, 0.5, 0.333333333, 0.25, 0.2 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    std::cout << "Input x2: " << ptxt2 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::RawPlainText raw1_ = FIDESlib::CKKS::GetRawPlainText(cc, ptxt1);
    FIDESlib::CKKS::RawPlainText raw2 = FIDESlib::CKKS::GetRawPlainText(cc, ptxt2);

    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
    FIDESlib::CKKS::Plaintext GPUpt1_(cc_, raw1_);
    FIDESlib::CKKS::Plaintext GPUpt2(cc_, raw2);

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());
        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);

        auto cMult = c1->Clone();
        for (int i = GPUct1.getLevel() + 1 - GPUct1.NoiseLevel; i >= 1; --i) {

            GPUct1.multPt(i % 2 ? GPUpt2 : GPUpt1_, false);
            cMult = cc->EvalMult(cMult, i % 2 ? ptxt2 : ptxt1);
            if (GPUcc.rescaleTechnique == CKKS::FIXEDMANUAL) {
                GPUct1.rescaleInternal();
                cMult = cc->Rescale(cMult);
            }
            {
                FIDESlib::CKKS::RawCipherText raw_res1;
                GPUct1.store(raw_res1);
                auto cResGPU(c3->Clone());
                GetOpenFHECipherText(cResGPU, raw_res1);
                lbcrypto::Plaintext resultGPU;

                lbcrypto::Plaintext result;
                cc->Decrypt(keys.secretKey, cMult, &result);

                std::cout << "MultPt:\n";
                std::cout << "Result " << result;
                ASSERT_EQ_CIPHERTEXT(cResGPU, cMult);
                cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

                std::cout << "Result GPU " << resultGPU;
            }
        }
    }
}

TEST_P(OpenFHEInterfaceTest, MultAllLevels) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 4.0, 2.0, 1.3333333333, 1.0, 0.5, 0.3333333333, 0.25, 0.2 };
    std::vector<double> x3 = { 0.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x2);
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2_1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2_2 = cc->Encrypt(keys.publicKey, ptxt2);
    auto c3 = cc->Encrypt(keys.publicKey, ptxt3);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);
    FIDESlib::CKKS::Ciphertext GPUct3(cc_, raw1);

    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    kskEval.Initialize(rawKskEval);
    cc_->AddEvalKey(std::move(kskEval));

    for (int i = 0; i < GPUcc.L - (GPUcc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT); ++i) {
        ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, i);

        auto c2 = i % 2 == 0 ? c2_2 : c2_1;

        FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, c2);
        FIDESlib::CKKS::Ciphertext GPUct2(cc_, raw2);
        lbcrypto::Plaintext result;

        c1 = cc->EvalMult(c1, c2);
        cc->RescaleInPlace(c1);
        cc->Decrypt(keys.secretKey, c1, &result);

        std::cout << "Mult " << i << " levels used:\n";
        std::cout << "Result " << result;

        auto cResGPU(c3);

        GPUct1.mult(GPUct2, GPUcc.rescaleTechnique == CKKS::FIXEDMANUAL);

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);

        GetOpenFHECipherText(cResGPU, raw_res1);

        lbcrypto::Plaintext resultGPU;

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        if (resultGPU->GetLogError() != resultGPU->GetLogError())
            OPENFHE_THROW("nan after decryption");
        std::cout << "Result GPU " << resultGPU;
        ASSERT_EQ_CIPHERTEXT(c1, cResGPU);

        GPUct3.mult(GPUct2, GPUcc.rescaleTechnique == CKKS::FIXEDMANUAL);

        FIDESlib::CKKS::RawCipherText raw_res2;
        GPUct3.store(raw_res2);

        GetOpenFHECipherText(cResGPU, raw_res2);

        lbcrypto::Plaintext resultGPU2;

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU2);
        if (resultGPU->GetLogError() != resultGPU->GetLogError())
            OPENFHE_THROW("nan after decryption");
        std::cout << "Result GPU " << resultGPU2;
        ASSERT_EQ_CIPHERTEXT(c1, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEInterfaceTest, RotateAllLevels) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalRotateKeyGen(keys.secretKey, { 1 });

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<double> x3 = { 0.0 };

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 1, cc);
    kskEval.Initialize(rawKskEval);
    GPUcc.AddRotationKey(1, std::move(kskEval));

    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    for (int i = 0; i <= GPUcc.L; ++i) {
        lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, i);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto c3 = cc->Encrypt(keys.publicKey, ptxt3);
        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        lbcrypto::Plaintext result;
        auto cAdd = cc->EvalRotate(c1, 1);

        cc->Decrypt(keys.secretKey, cAdd, &result);

        std::cout << "Rotate " << i << " levels down:\n";
        std::cout << "Result " << result;

        GPUct1.rotate(1, true);
        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        HipCheckErrorMod;

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        ASSERT_ERROR_OK(result, resultGPU);
        ASSERT_EQ_CIPHERTEXT(cResGPU, cAdd);

        std::cout << "Result GPU " << resultGPU;
    }
}

TEST_P(OpenFHEInterfaceTest, SquareAllLevels) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    fideslibParams.batch = 3;
    std::cout << "Batch " << 3 << std::endl;
    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);

    kskEval.Initialize(rawKskEval);
    cc_->AddEvalKey(std::move(kskEval));

    for (int i = 0; i < GPUcc.L; ++i) {
        std::cout << "Dropped " << i << " levels.\n";

        lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, i);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto c3 = cc->Encrypt(keys.publicKey, ptxt1);

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        lbcrypto::Plaintext result;
        auto cAdd = cc->EvalSquare(c1);

        cc->Decrypt(keys.secretKey, cAdd, &result);

        std::cout << "Mult:\n";
        std::cout << "Result " << result;

        GPUct1.square(false);

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c3);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEInterfaceTest, HoistedRotateAllLevels) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalRotateKeyGen(keys.secretKey, { 1, 2, 3, 4 });

    fideslibParams.batch = 3;
    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<double> x3 = { 0.0 };
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    FIDESlib::CKKS::KeySwitchingKey kskRot1(cc_);
    FIDESlib::CKKS::KeySwitchingKey kskRot2(cc_);
    FIDESlib::CKKS::KeySwitchingKey kskRot3(cc_);
    FIDESlib::CKKS::KeySwitchingKey kskRot4(cc_);

    FIDESlib::CKKS::RawKeySwitchKey rawkskRot1 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 1, cc);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot2 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 2, cc);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot3 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 3, cc);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot4 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 4, cc);

    kskRot1.Initialize(rawkskRot1);
    kskRot2.Initialize(rawkskRot2);
    kskRot3.Initialize(rawkskRot3);
    kskRot4.Initialize(rawkskRot4);

    GPUcc.AddRotationKey(1, std::move(kskRot1));
    GPUcc.AddRotationKey(2, std::move(kskRot2));
    GPUcc.AddRotationKey(3, std::move(kskRot3));
    GPUcc.AddRotationKey(4, std::move(kskRot4));

    for (int i = 0; i <= GPUcc.L; ++i) {
        std::cout << "Dropped levels: " << i << std::endl;

        lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, i);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto r1 = cc->Encrypt(keys.publicKey, ptxt1);
        auto r2 = cc->Encrypt(keys.publicKey, ptxt1);
        auto r3 = cc->Encrypt(keys.publicKey, ptxt1);
        auto r4 = cc->Encrypt(keys.publicKey, ptxt1);

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, r1);
        FIDESlib::CKKS::Ciphertext GPUr1(cc_, raw2);
        FIDESlib::CKKS::Ciphertext GPUr2(cc_, raw2);
        FIDESlib::CKKS::Ciphertext GPUr3(cc_, raw2);
        FIDESlib::CKKS::Ciphertext GPUr4(cc_, raw2);

        lbcrypto::Plaintext result1, result2, result3, result4;
        auto cpu_r1 = cc->EvalRotate(c1, 1);
        auto cpu_r2 = cc->EvalRotate(c1, 2);
        auto cpu_r3 = cc->EvalRotate(c1, 3);
        auto cpu_r4 = cc->EvalRotate(c1, 4);

        std::cout << "Rotate:\n";
        cc->Decrypt(keys.secretKey, cpu_r1, &result1);
        std::cout << "Result " << result1;
        cc->Decrypt(keys.secretKey, cpu_r2, &result2);
        std::cout << "Result " << result2;
        cc->Decrypt(keys.secretKey, cpu_r3, &result3);
        std::cout << "Result " << result3;
        cc->Decrypt(keys.secretKey, cpu_r4, &result4);
        std::cout << "Result " << result4;

        GPUct1.rotate_hoisted({ 1, 2, 3, 4 }, { &GPUr1, &GPUr2, &GPUr3, &GPUr4 }, false);

        FIDESlib::CKKS::RawCipherText raw_res1;

        auto cResGPU(c1);
        lbcrypto::Plaintext resultGPU;

        GPUr1.store(raw_res1);
        GetOpenFHECipherText(cResGPU, raw_res1);

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        ASSERT_ERROR_OK(result1, resultGPU);
        ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r1);

        GPUr2.store(raw_res1);
        GetOpenFHECipherText(cResGPU, raw_res1);

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        ASSERT_ERROR_OK(result2, resultGPU);
        ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r2);

        GPUr3.store(raw_res1);
        GetOpenFHECipherText(cResGPU, raw_res1);

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        ASSERT_ERROR_OK(result3, resultGPU)
        ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r3);

        GPUr4.store(raw_res1);
        GetOpenFHECipherText(cResGPU, raw_res1);

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        ASSERT_ERROR_OK(result4, resultGPU);
        ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r4);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEInterfaceTest, AccumAllLevels) {

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalRotateKeyGen(keys.secretKey, { 1, 2, 3, 4 });

    fideslibParams.batch = 3;
    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    std::vector<double> x3 = { 0.0 };
    lbcrypto::Plaintext ptxt3 = cc->MakeCKKSPackedPlaintext(x3);

    auto rotations = CKKS::GetAccumulateRotationIndices(4, 1, 8);

    CKKS::GenAndAddRotationKeys(cc, keys, cc_, rotations);

    for (int i = 0; i <= GPUcc.L; ++i) {
        std::cout << "Dropped levels: " << i << std::endl;

        lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, i);

        std::cout << "Input x1: " << ptxt1 << std::endl;

        auto c1 = cc->Encrypt(keys.publicKey, ptxt1);

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
        FIDESlib::CKKS::Ciphertext GPUct1(cc_, raw1);

        lbcrypto::Plaintext result1;

        auto cpu_r1 = c1->Clone();
        lbcrypto::FHECKKSRNS::EvalPartialSumInPlace(cpu_r1, 1, 8);

        std::cout << "Rotate:\n";
        cc->Decrypt(keys.secretKey, cpu_r1, &result1);
        std::cout << "Result " << result1;

        CKKS::Accumulate(GPUct1, 2, 1, 8);

        FIDESlib::CKKS::RawCipherText raw_res1;

        auto cResGPU(c1);

        lbcrypto::Plaintext resultGPU;

        GPUct1.store(raw_res1);
        GetOpenFHECipherText(cResGPU, raw_res1);
        cResGPU->SetSlots(8);

        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        ASSERT_ERROR_OK(result1, resultGPU)
        ASSERT_EQ_CIPHERTEXT(cResGPU, cpu_r1);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEInterfaceTest, MatVec) {

    cc->Enable(lbcrypto::PKE);

    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->Enable(lbcrypto::KEYSWITCH);
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);

    kskEval.Initialize(rawKskEval);
    cc_->AddEvalKey(std::move(kskEval));

    cc->EvalRotateKeyGen(keys.secretKey, { 1 });

    std::vector<double> x1 = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

    std::vector<double> x[8] = { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 }, { 5.0 }, { 6.0 }, { 7.0 }, { 8.0 } };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, GPUcc.L - 3);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    std::vector<lbcrypto::Plaintext> ptxt;
    for (int i = 0; i < 8; ++i) {
        ptxt.emplace_back(cc->MakeCKKSPackedPlaintext(x[i], 1, GPUcc.L - 3));
    }
    std::cout << "Input x2: " << ptxt[0] << std::endl;

    FIDESlib::CKKS::KeySwitchingKey kskRot1(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawkskRot1 = FIDESlib::CKKS::GetRotationKeySwitchKey(keys, 1, cc);
    kskRot1.Initialize(rawkskRot1);
    GPUcc.AddRotationKey(1, std::move(kskRot1));

    if (1) {
        using Cipher = lbcrypto::Ciphertext<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>;
        std::vector<Cipher> ct;
        std::vector<Cipher> ct2;
        for (int i = 0; i < 8; ++i) {
            ct.emplace_back(cc->Encrypt(keys.publicKey, ptxt1));
            ct2.emplace_back(cc->Encrypt(keys.publicKey, ptxt[i]));
        }

        std::vector<FIDESlib::CKKS::Ciphertext> GPUct;
        GPUct.reserve(8);
        std::vector<FIDESlib::CKKS::Ciphertext*> GPUct_(8);
        for (int i = 0; i < 8; ++i) {
            FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ct[i]);
            GPUct.emplace_back(cc_, raw1);
            GPUct_[i] = &GPUct[i];
            if (GPUct[i].NoiseLevel == 2)
                GPUct[i].rescaleInternal();
        }

        std::vector<FIDESlib::CKKS::Ciphertext> GPUct2;
        GPUct2.reserve(8);
        std::vector<FIDESlib::CKKS::Ciphertext*> GPUct2_(8);
        for (int i = 0; i < 8; ++i) {
            FIDESlib::CKKS::RawCipherText raw2 = FIDESlib::CKKS::GetRawCipherText(cc, ct2[i]);
            GPUct2.emplace_back(cc_, raw2);
            GPUct2_[i] = &GPUct2[i];
            if (GPUct2[i].NoiseLevel == 2)
                GPUct2[i].rescaleInternal();
        }

        cc->GetScheme()->EvalMultInPlace(ct[0], ct2[0], cc->GetEvalMultKeyVector(keys.secretKey->GetKeyTag()).front());
        for (int i = 1; i < 8; ++i) {

            cc->GetScheme()->EvalMultInPlace(ct[i], ct2[i], cc->GetEvalMultKeyVector(keys.secretKey->GetKeyTag()).front());
            cc->EvalAddInPlace(ct[0], ct[i]);
        }

        {
            lbcrypto::Plaintext resultCPU;
            cc->Decrypt(keys.secretKey, ct[0], &resultCPU);
            std::cout << "Result CPU " << resultCPU;
        }
        CKKS::Ciphertext result(cc_);
        result.dotProduct(GPUct_, GPUct2_, false);

        {
            FIDESlib::CKKS::RawCipherText raw1;
            result.store(raw1);

            Cipher cResGPU(ct[1]  );
            FIDESlib::CKKS::GetOpenFHECipherText(cResGPU, raw1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU " << resultGPU;
            lbcrypto::Plaintext resultCPU;
            cc->Decrypt(keys.secretKey, ct[0], &resultCPU);
            std::cout << "Result CPU " << resultCPU;
            ASSERT_ERROR_OK(resultCPU, resultGPU);

        }
    }

    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, MatVecPt) {

    cc->Enable(lbcrypto::PKE);

    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

    std::vector<double> x[8] = { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 }, { 5.0 }, { 6.0 }, { 7.0 }, { 8.0 } };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    std::vector<lbcrypto::Plaintext> ptxt;
    for (int i = 0; i < 8; ++i) {
        ptxt.emplace_back(cc->MakeCKKSPackedPlaintext(x[i]));
    }
    std::cout << "Input x2: " << ptxt[0] << std::endl;
    using Cipher = lbcrypto::Ciphertext<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>;
    std::vector<Cipher> ct;
    for (int i = 0; i < 8; ++i)
        ct.emplace_back(cc->Encrypt(keys.publicKey, ptxt1));

    if (1) {
        std::vector<FIDESlib::CKKS::Ciphertext> GPUct;

        for (int i = 0; i < 8; ++i) {
            FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ct[i]);
            GPUct.emplace_back(cc_, raw1);
        }

        std::vector<FIDESlib::CKKS::Plaintext> GPUpt;
        for (int i = 0; i < 8; ++i) {
            FIDESlib::CKKS::RawPlainText raw2 = FIDESlib::CKKS::GetRawPlainText(cc, ptxt[i]);
            GPUpt.emplace_back(cc_, raw2);
        }

        cc->GetScheme()->EvalMultInPlace(ct[0], ptxt[0]);
        for (int i = 1; i < 8; ++i) {

            cc->GetScheme()->EvalMultInPlace(ct[i], ptxt[i]);
            cc->EvalAddInPlace(ct[0], ct[i]);
        }

        lbcrypto::Plaintext resultCPU;
        cc->Decrypt(keys.secretKey, ct[0], &resultCPU);
        std::cout << "Result CPU " << resultCPU;
        GPUct[0].multPt(GPUpt[0], false);

        for (int i = 1; i < 8; ++i) {
            GPUct[i].multPt(GPUpt[i], false);

            GPUct[0].add(GPUct[i]);
        }

        {
            FIDESlib::CKKS::RawCipherText raw1;
            GPUct[0].store(raw1);

            Cipher cResGPU(ct[1]  );
            FIDESlib::CKKS::GetOpenFHECipherText(cResGPU, raw1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU " << resultGPU;

            ASSERT_EQ_CIPHERTEXT(cResGPU, ct[0]);
        }
    }
    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, MatVecPtScalar) {

    cc->Enable(lbcrypto::PKE);

    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);

    std::vector<double> x1 = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };

    std::vector<double> x[8] = { { 1.0 }, { 2.0 }, { 3.0 }, { 4.0 }, { 5.0 }, { 6.0 }, { 7.0 }, { 8.0 } };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    using Cipher = lbcrypto::Ciphertext<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>;
    std::vector<Cipher> ct;
    for (int i = 0; i < 8; ++i)
        ct.emplace_back(cc->Encrypt(keys.publicKey, ptxt1));

    if (1) {
        std::vector<FIDESlib::CKKS::Ciphertext> GPUct;
        for (int i = 0; i < 8; ++i) {
            FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ct[i]);
            GPUct.emplace_back(cc_, raw1);
        }

        cc->GetScheme()->EvalMultInPlace(ct[0], x[0][0]);
        for (int i = 1; i < 8; ++i) {

            cc->GetScheme()->EvalMultInPlace(ct[i], x[i][0]);
            cc->EvalAddInPlace(ct[0], ct[i]);
        }

        lbcrypto::Plaintext resultCPU;
        cc->Decrypt(keys.secretKey, ct[0], &resultCPU);
        std::cout << "Result CPU " << resultCPU;
        GPUct[0].multScalar(x[0][0], false);

        for (int i = 1; i < 8; ++i) {
            GPUct[i].multScalar(x[i][0], false);

            GPUct[0].add(GPUct[i]);
        }

        {
            FIDESlib::CKKS::RawCipherText raw1;
            GPUct[0].store(raw1);

            Cipher cResGPU(ct[1]  );
            FIDESlib::CKKS::GetOpenFHECipherText(cResGPU, raw1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU " << resultGPU;

            ASSERT_EQ_CIPHERTEXT(cResGPU, ct[0]);
        }
    }
    HipCheckErrorMod;
}

TEST_P(OpenFHEInterfaceTest, WSum) {

    cc->Enable(lbcrypto::PKE);

    cc->Enable(lbcrypto::LEVELEDSHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };

    std::vector<double> x = { 1.0, 1e-14, 1e-14, 1e-15, 1e-16, 6.0, 7.0, 8.0, 9.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    using Cipher = lbcrypto::Ciphertext<lbcrypto::DCRTPolyImpl<bigintdyn::mubintvec<bigintdyn::ubint<unsigned long>>>>;
    std::vector<Cipher> ct;
    for (int i = 0; i < 8; ++i) {
        ct.emplace_back(cc->Encrypt(keys.publicKey, ptxt1));
        if (ct.back()->GetNoiseScaleDeg() == 2)
            cc->GetScheme()->ModReduceInternalInPlace(ct.back(), 1);
    }

    if (1) {
        std::vector<FIDESlib::CKKS::Ciphertext> GPUct;
        for (int i = 0; i < 8; ++i) {
            FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ct[i]);
            GPUct.emplace_back(cc_, raw1);
        }
        std::vector<FIDESlib::CKKS::Ciphertext*> GPUct_ptr(8);
        for (int i = 0; i < 8; ++i) {
            GPUct_ptr[i] = &GPUct[i];
        }

        auto res = lbcrypto::AdvancedSHECKKSRNS::EvalPartialLinearWSumWithBias_(ct, x, x[0], 8, ct[0]->GetLevel() + 1, false);

        lbcrypto::Plaintext resultCPU;
        cc->Decrypt(keys.secretKey, res, &resultCPU);
        std::cout << "Result CPU " << resultCPU;

        CKKS::Ciphertext GPUct_res(cc_);

        GPUct_res.evalPartialLinearWSumWithBias(GPUct_ptr, x, x[0], 8, GPUct[0].getLevel() - 1, false);
        {
            FIDESlib::CKKS::RawCipherText raw1;
            GPUct_res.store(raw1);

            Cipher cResGPU(ct[1]  );
            FIDESlib::CKKS::GetOpenFHECipherText(cResGPU, raw1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU " << resultGPU;

            ASSERT_EQ_CIPHERTEXT(cResGPU, res);
        }

        auto results = CKKS::Ciphertext::evalMultiplePartialLinearWSumWithBias(
            GPUct_ptr, { x, x, x }, { GPUct[0].getLevel() - 2, GPUct[0].getLevel() - 1, GPUct[0].getLevel() - 2 }, false);

        {
            FIDESlib::CKKS::RawCipherText raw1;
            results[1].store(raw1);

            Cipher cResGPU(ct[1]  );
            FIDESlib::CKKS::GetOpenFHECipherText(cResGPU, raw1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU " << resultGPU;
            ASSERT_ERROR_OK(resultCPU, resultGPU);
            ASSERT_EQ_CIPHERTEXT(cResGPU, res);
        }
    }
    HipCheckErrorMod;
}

INSTANTIATE_TEST_SUITE_P(OpenFHEInterfaceTests, OpenFHEInterfaceTest, testing::Values(TTALL64BOOT));

class OpenFHEBootstrapTest : public GeneralParametrizedTest {};

TEST_P(OpenFHEBootstrapTest, ApproxModEval) {

    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, -0.75, -0.50, -0.25, 0.1, -0.1 };

    int slots = cc->GetRingDimension() / 2;
    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;
    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 5, 5 }, { 0, 0 }, slots, 0, true);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);
    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
    kskEval.Initialize(rawKskEval);
    GPUcc.AddEvalKey(std::move(kskEval));

    auto ctxtEnc = cc->Encrypt(keys.publicKey, ptxt1);
    auto ctxtEncI = cc->Encrypt(keys.publicKey, ptxt2);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    std::cout << "Dense ModEval" << std::endl;

    constexpr bool previous = false;
    FIDESlib::CKKS::RawCipherText raw1;
    FIDESlib::CKKS::RawCipherText raw2;
    FIDESlib::CKKS::Ciphertext GPUct1(cc_);
    FIDESlib::CKKS::Ciphertext GPUct2(cc_);
    if constexpr (previous) {
        raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ctxtEnc);
        GPUct1.load(raw1);
        FIDESlib::CKKS::Ciphertext aux(cc_);
        HIP_CHECK(hipDeviceSynchronize());

        aux.conjugate(GPUct1);
        HIP_CHECK(hipDeviceSynchronize());
        HIP_CHECK(hipDeviceSynchronize());
        GPUct2.sub(GPUct1, aux);
        HIP_CHECK(hipDeviceSynchronize());
        GPUct1.add(aux);
        HIP_CHECK(hipDeviceSynchronize());

        GPUct2.multMonomial(3 * 2 * GPUcc.N / 4);
        HIP_CHECK(hipDeviceSynchronize());

        HIP_CHECK(hipDeviceSynchronize());
        if (GPUcc.rescaleTechnique == CKKS::FIXEDMANUAL) {
            GPUct1.rescaleInternal();
            GPUct2.rescaleInternal();
        }
    }

    if (0) {
        auto FHE = std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE);
        auto evalKeyMap = cc->GetEvalAutomorphismKeyMap(ctxtEnc->GetKeyTag());
        auto conj = FHE->Conjugate(ctxtEnc, evalKeyMap);

        auto ctxtEncI = cc->EvalSub(ctxtEnc, conj);
        cc->EvalAddInPlace(ctxtEnc, conj);

        cc->GetScheme()->MultByMonomialInPlace(ctxtEncI, 3 * GPUcc.N * 2 / 4);

        if (ctxtEnc->GetNoiseScaleDeg() > 1) {
            cc->ModReduceInPlace(ctxtEnc);
            cc->ModReduceInPlace(ctxtEncI);
        }
    } else {
    }

    if constexpr (!previous) {
        raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ctxtEnc);
        GPUct1.load(raw1);
        raw2 = FIDESlib::CKKS::GetRawCipherText(cc, ctxtEncI);
        GPUct2.load(raw2);
    }

    {
        lbcrypto::Plaintext result;
        cc->Decrypt(keys.secretKey, ctxtEnc, &result);
        lbcrypto::Plaintext result2;
        cc->Decrypt(keys.secretKey, ctxtEncI, &result2);

        std::cout << "Starting point after coeffs to slots:\n";

        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU = c2->Clone();
            GetOpenFHECipherText(cResGPU, raw_res1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

            HipCheckErrorMod;
            ASSERT_ERROR_OK(result, resultGPU);
            ASSERT_EQ_CIPHERTEXT(ctxtEnc, cResGPU);
        }
        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct2.store(raw_res1);
            auto cResGPU = c2->Clone();
            GetOpenFHECipherText(cResGPU, raw_res1);
            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

            HipCheckErrorMod;
            ASSERT_ERROR_OK(result2, resultGPU);
            ASSERT_EQ_CIPHERTEXT(ctxtEncI, cResGPU);
        }
    }

    ctxtEnc = cc->EvalChebyshevSeries(ctxtEnc, GPUcc.GetCoeffsChebyshev(), -1.0, 1.0);
    ctxtEncI = cc->EvalChebyshevSeries(ctxtEncI, GPUcc.GetCoeffsChebyshev(), -1.0, 1.0);

    if (true

    ) {
        if (false) {

            cc->GetScheme()->ModReduceInternalInPlace(ctxtEnc, lbcrypto::BASE_NUM_LEVELS_TO_DROP);
            cc->GetScheme()->ModReduceInternalInPlace(ctxtEncI, lbcrypto::BASE_NUM_LEVELS_TO_DROP);
        }
        uint32_t numIter;

        numIter = GPUcc.GetDoubleAngleIts();
        std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE)->ApplyDoubleAngleIterations(ctxtEnc, numIter);

        std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE)->ApplyDoubleAngleIterations(ctxtEncI, numIter);

        for (const auto& i : ctxtEnc->GetElements().at(0).m_vectors) {
            std::cout << "(" << i.m_params->GetModulus() << ", " << i.m_values->at(0) << ") ";
        }
        std::cout << std::endl;

        for (const auto& i : ctxtEncI->GetElements().at(0).m_vectors) {
            std::cout << "(" << i.m_params->GetModulus() << ", " << i.m_values->at(0) << ") ";
        }
        std::cout << std::endl;
    }

    cc->GetScheme()->MultByMonomialInPlace(ctxtEncI, cc->GetRingDimension() / 2);
    cc->EvalAddInPlace(ctxtEnc, ctxtEncI);

    cc->GetScheme()->MultByIntegerInPlace(ctxtEnc, 1.0);

    for (const auto& i : ctxtEnc->GetElements().at(0).m_vectors) {
        std::cout << "(" << i.m_params->GetModulus() << ", " << i.m_values->at(0) << ") ";
    }
    std::cout << std::endl;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());
        FIDESlib::CKKS::Ciphertext GPUct1_(cc_);
        FIDESlib::CKKS::Ciphertext GPUct2_(cc_);
        GPUct1_.copy(GPUct1);
        GPUct2_.copy(GPUct2);
        HIP_CHECK(hipDeviceSynchronize());

        FIDESlib::CKKS::approxModReduction(GPUct1_, GPUct2_, kskEval, 1.0);

        {
            lbcrypto::Plaintext result;

            cc->Decrypt(keys.secretKey, ctxtEnc, &result);

            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1_.store(raw_res1);
            auto cResGPU = c2->Clone();
            GetOpenFHECipherText(cResGPU, raw_res1);
            lbcrypto::Plaintext resultGPU;
            HipCheckErrorMod;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

            HipCheckErrorMod;
            ASSERT_ERROR_OK(result, resultGPU);
            ASSERT_EQ_CIPHERTEXT(ctxtEnc, cResGPU);
        }

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, ApproxModEvalSparse) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);

    std::vector<double> x1 = { 0.25 / 2.0, 0.5 / 2.0, 0.75 / 2.0, -0.75 / 2.0, -0.50 / 2.0, -0.25 / 2.0, 0.1 / 2.0, -0.1 / 2.0 };

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, 8);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, 8);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 1, 1 }, { 0, 0 }, 8);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, 8);

    auto raised = c1;

    auto ctxtEnc = c1->Clone();
    auto ctxtEnc_ = c1->Clone();
    {
        lbcrypto::Plaintext result;
        cc->Decrypt(keys.secretKey, ctxtEnc, &result);

        std::cout << "Starting point after coeffs to slots:\n";
        std::cout << "Result " << result;
    }

    {
        FIDESlib::CKKS::Context& cc_ = GPUcc;
        cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
        FIDESlib::CKKS::ContextData& GPUcc = *cc_;

        FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, 8, cc_);
        FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
        FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
        kskEval.Initialize(rawKskEval);
        GPUcc.AddEvalKey(std::move(kskEval));

        FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, ctxtEnc_);
        FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
        std::cout << "coefficients ";
        for (auto& i : GPUcc.GetCoeffsChebyshev())
            std::cout << i << " ";
        std::cout << std::endl;

        std::cout << "coefficients ";
        for (auto& i : GPUcc.GetCoeffsChebyshev())
            std::cout << i << " ";

        ctxtEnc = ctxtEnc_->Clone();
        std::cout << std::endl;

        ctxtEnc = cc->EvalChebyshevSeries(ctxtEnc, GPUcc.GetCoeffsChebyshev(), -1.0, 1.0);

        if (true

        ) {
            if (false
            ) {

            }
            uint32_t numIter;

            numIter = GPUcc.GetDoubleAngleIts();
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE)->ApplyDoubleAngleIterations(ctxtEnc, numIter);
        }

        cc->GetScheme()->MultByIntegerInPlace(ctxtEnc, 1);

        cc->Decrypt(keys.secretKey, ctxtEnc, &result);

        std::cout << "After ApproxModEval CPU:\n";
        std::cout << "Result " << result;

        for (int batch : { 2 }) {
            fideslibParams.batch = batch;
            std::cout << "Batch " << batch << std::endl;
            GPUcc.batch = batch;
            HIP_CHECK(hipDeviceSynchronize());
            FIDESlib::CKKS::Ciphertext GPUct1(cc_);
            GPUct1.copy(GPUct1_);

            FIDESlib::CKKS::approxModReductionSparse(GPUct1, 1);

            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);

            {

                auto cResGPU = c2->Clone();
                GetOpenFHECipherText(cResGPU, raw_res1);
                lbcrypto::Plaintext resultGPU;
                cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
                std::cout << "Result GPU after ApproxModEval" << resultGPU;
                HipCheckErrorMod;
                ASSERT_ERROR_OK(result, resultGPU);
                ASSERT_EQ_CIPHERTEXT(ctxtEnc, cResGPU);
            }

            HipCheckErrorMod;
        }
    }
}

TEST_P(OpenFHEBootstrapTest, LinearTransform) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 0.1, -0.1, -0.75, -0.5, -0.25 };
    ;

    const int slots = 32;

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, GPUcc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT ? 2 : 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 1, 1 }, { 4, 4 }, slots);

    std::cout << "Generate keys" << std::endl;

    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    std::cout << "Run bootstrap start" << std::endl;
    auto FHE = std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE);
    auto raised = c1->Clone();

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, raised);
    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
    {
        lbcrypto::Plaintext result;
        cc->Decrypt(keys.secretKey, raised, &result);

        std::cout << "Before linear transform:\n";
        std::cout << "Result " << result;

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1_.store(raw_res1);
        auto cResGPU = c2->Clone();
        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        HipCheckErrorMod;
        ASSERT_ERROR_OK(result, resultGPU);
        ASSERT_EQ_CIPHERTEXT(raised, cResGPU);
    }

    std::cout << "Run linear transform" << std::endl;

    auto& plains = FHE->m_bootPrecomMap.at(slots)->m_U0hatTPre;
    auto ctxtEnc = FHE->EvalLinearTransform(plains, raised);

    auto evalKeyMap = cc->GetEvalAutomorphismKeyMap(ctxtEnc->GetKeyTag());
    auto conj = FHE->Conjugate(ctxtEnc, evalKeyMap);
    cc->EvalAddInPlace(ctxtEnc, conj);

    cc->Decrypt(keys.secretKey, ctxtEnc, &result);

    std::cout << "After linear transform:\n";
    std::cout << "Result " << result;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "GPUs " << GPUcc.GPUid.size() << std::endl;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);

        std::cout << "Run linear transform GPU" << std::endl;

        HipCheckErrorMod;
        FIDESlib::CKKS::EvalLinearTransform(GPUct1, slots, false);
        HipCheckErrorMod;
        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU = c2->Clone();
            GetOpenFHECipherText(cResGPU, raw_res1);

            cResGPU->SetSlots(ctxtEnc->GetSlots());

            {
                auto evalKeyMap = cc->GetEvalAutomorphismKeyMap(cResGPU->GetKeyTag());
                auto conj = FHE->Conjugate(cResGPU, evalKeyMap);
                cc->EvalAddInPlace(cResGPU, conj);
            }

            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU after LT" << resultGPU;
            HipCheckErrorMod;
            ASSERT_ERROR_OK(result, resultGPU);
            ASSERT_EQ_CIPHERTEXT(ctxtEnc, cResGPU);
        }

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, CoeffsToSlots) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 0.1, -0.1, -0.75, -0.5, -0.25 };

    int slots = GPUcc.N / 2;
    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, GPUcc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT ? 2 : 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 3, 3 }, { 16, 16 }, slots);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    std::cout << "Run bootstrap start" << std::endl;
    auto FHE = std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE);
    auto raised = c1->Clone();

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, raised);
    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
    {
        lbcrypto::Plaintext result;
        cc->Decrypt(keys.secretKey, raised, &result);

        std::cout << "Before linear transform:\n";
        std::cout << "Result " << result;

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1_.store(raw_res1);
        auto cResGPU = c2->Clone();
        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        HipCheckErrorMod;
        ASSERT_ERROR_OK(result, resultGPU);
        ASSERT_EQ_CIPHERTEXT(raised, cResGPU);
    }

    std::cout << "Run CoeffToSlot" << std::endl;

    auto ctxtEnc = FHE->EvalCoeffsToSlots(FHE->m_bootPrecomMap.at(slots)->m_U0hatTPreFFT, raised);
    auto evalKeyMap = cc->GetEvalAutomorphismKeyMap(ctxtEnc->GetKeyTag());
    auto conj = FHE->Conjugate(ctxtEnc, evalKeyMap);
    cc->EvalAddInPlace(ctxtEnc, conj);

    cc->Decrypt(keys.secretKey, ctxtEnc, &result);

    std::cout << "After CoeffToSlot:\n";
    std::cout << "Result " << result;

    std::cout << "Run CoeffToSlot GPU" << std::endl;
    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());
        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);

        HipCheckErrorMod;
        FIDESlib::CKKS::EvalCoeffsToSlots(GPUct1, slots, false);

        HipCheckErrorMod;
        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU = c2->Clone();
            GetOpenFHECipherText(cResGPU, raw_res1);

            {
                auto evalKeyMap = cc->GetEvalAutomorphismKeyMap(cResGPU->GetKeyTag());
                auto conj = FHE->Conjugate(cResGPU, evalKeyMap);
                cc->EvalAddInPlace(cResGPU, conj);
            }

            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU after LT" << resultGPU;
            HipCheckErrorMod;

            ASSERT_EQ_CIPHERTEXT(cResGPU, ctxtEnc);
        }

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, SlotsToCoeffs) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 0.1, -0.1, -0.75, -0.5, -0.25 };

    int slots = GPUcc.N / 2;
    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, (GPUcc.rescaleTechnique == CKKS::FLEXIBLEAUTOEXT ? 2 : 1) + 3 + (7 + 6), nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 3, 3 }, { 16, 16 }, slots);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    std::cout << "Run bootstrap start" << std::endl;
    auto FHE = std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE);
    auto raised = c1->Clone();

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, raised);
    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);
    {
        lbcrypto::Plaintext result;
        cc->Decrypt(keys.secretKey, raised, &result);

        std::cout << "Before linear transform:\n";
        std::cout << "Result " << result;

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1_.store(raw_res1);
        auto cResGPU = c2->Clone();
        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
        std::cout << "Result GPU " << resultGPU;
        HipCheckErrorMod;
        ASSERT_ERROR_OK(result, resultGPU);
        ASSERT_EQ_CIPHERTEXT(raised, cResGPU);
    }

    std::cout << "Run SlotsToCoeffs" << std::endl;

    auto ctxtEnc = FHE->EvalSlotsToCoeffs(FHE->m_bootPrecomMap.at(slots)->m_U0PreFFT, raised);

    cc->Decrypt(keys.secretKey, ctxtEnc, &result);

    std::cout << "After SlotsToCoeffs:\n";
    std::cout << "Result " << result;

    std::cout << "Run SlotsToCoeffs GPU" << std::endl;
    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());
        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);

        FIDESlib::CKKS::EvalCoeffsToSlots(GPUct1, slots, true);

        {
            FIDESlib::CKKS::RawCipherText raw_res1;
            GPUct1.store(raw_res1);
            auto cResGPU = c2->Clone();
            GetOpenFHECipherText(cResGPU, raw_res1);

            cResGPU->SetSlots(ctxtEnc->GetSlots());

            lbcrypto::Plaintext resultGPU;
            cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);
            std::cout << "Result GPU after SlotsToCoeffs" << resultGPU;
            HipCheckErrorMod;

            ASSERT_EQ_CIPHERTEXT(cResGPU, ctxtEnc);
        }

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, OpenFHEBootstrap) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalMultKeyGen(keys.secretKey);

    int slots = 1 << 5;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 2, 2 }, { 0, 0 }, slots);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, raw_param.L - 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalBootstrap(c1);

    lbcrypto::Plaintext result;
    std::cout << cAdd->GetLevel() << "\n";
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Result " << result;

    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::Ciphertext GPUct_o(cc_, raw1);

    if constexpr (true) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "Initial ";
        for (auto& j : GPUct_o.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb)
                SWITCH(i, printThisLimb(1));
        }
        HIP_CHECK(hipDeviceSynchronize());
    }
    HipCheckErrorMod;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;

        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        for (int i = 0; i < 1; ++i) {
            GPUct1.copy(GPUct_o);

            HIP_CHECK(hipDeviceSynchronize());

            FIDESlib::CKKS::Bootstrap(GPUct1, slots, false);

        }

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c2);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;

        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, OpenFHEBootstrapIterative) {
    CKKS::DeregisterAllContexts();

    uint32_t precision = 10;

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalMultKeyGen(keys.secretKey);

    int slots = 1 << 5;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 2, 2 }, { 0, 0 }, slots);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, raw_param.L - 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalBootstrap(c1, 2, precision);

    lbcrypto::Plaintext result;
    std::cout << cAdd->GetLevel() << "\n";
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Result " << result;

    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::Ciphertext GPUct_o(cc_, raw1);

    HipCheckErrorMod;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;

        GPUcc.batch = batch;
        hipDeviceSynchronize();

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        for (int i = 0; i < 1; ++i) {
            GPUct1.copy(GPUct_o);

            hipDeviceSynchronize();

            FIDESlib::CKKS::Bootstrap(GPUct1, slots, false, 2, precision);
        }

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c2);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, OpenFHEBootstrapStCFirst) {
    CKKS::DeregisterAllContexts();

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalMultKeyGen(keys.secretKey);

    int slots = 1 << 5;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 2, 2 }, { 0, 0 }, slots, 0, true,  true);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);

    const auto st = std::dynamic_pointer_cast<lbcrypto::CryptoParametersCKKSRNS>(cc->GetCryptoParameters())->GetScalingTechnique();
    const uint32_t expectedLevel = raw_param.L - 3 - (st == lbcrypto::ScalingTechnique::FLEXIBLEAUTOEXT);

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, expectedLevel, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalBootstrap(c1);

    lbcrypto::Plaintext result;
    std::cout << cAdd->GetLevel() << "\n";
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Result " << result;

    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::Ciphertext GPUct_o(cc_, raw1);

    HipCheckErrorMod;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;

        GPUcc.batch = batch;
        hipDeviceSynchronize();

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        for (int i = 0; i < 1; ++i) {
            GPUct1.copy(GPUct_o);

            hipDeviceSynchronize();

            FIDESlib::CKKS::Bootstrap(GPUct1, slots, false);
        }

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c2);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, OpenFHEBootstrapManualPrescale) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

    cc->EvalMultKeyGen(keys.secretKey);

    int slots = 1 << 4;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 2, 2 }, { 2, 2 }, slots);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, raw_param.L - 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    auto cAdd = cc->EvalBootstrap(c1);

    lbcrypto::Plaintext result;
    std::cout << cAdd->GetLevel() << "\n";
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Result " << result;

    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
    kskEval.Initialize(rawKskEval);
    GPUcc.AddEvalKey(std::move(kskEval));

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);
    FIDESlib::CKKS::Ciphertext GPUct_o(cc_, raw1);

    if constexpr (true) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "Initial ";
        for (auto& j : GPUct_o.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb)
                SWITCH(i, printThisLimb(1));
        }
        HIP_CHECK(hipDeviceSynchronize());
    }
    HipCheckErrorMod;

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;

        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        for (int i = 0; i < 1; ++i) {
            GPUct1.copy(GPUct_o);
            HIP_CHECK(hipDeviceSynchronize());
            GPUct1.dropToLevel(1);
            GPUct1.multScalar(CKKS::GetPreScaleFactor(cc_, slots), true);
            FIDESlib::CKKS::Bootstrap(GPUct1, slots, true);
        }

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c2);

        GetOpenFHECipherText(cResGPU, raw_res1);
        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_ERROR_OK(result, resultGPU);
        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, OpenFHEBootstrapLT) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    int slots = 32;

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, GPUcc.L - 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    {
        lbcrypto::Plaintext result;
        cc->Decrypt(keys.secretKey, c1, &result);

        std::cout << "Result " << result;
    }

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);

    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;
    cc->EvalBootstrapSetup({ 1, 1 }, { 4, 4 }, slots, 0, true, false);

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    auto cAdd = cc->EvalBootstrap(c1);

    std::cout << cAdd->GetLevel() << "\n";
    cc->Decrypt(keys.secretKey, cAdd, &result);
    std::cout << "Result " << result;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
    kskEval.Initialize(rawKskEval);
    GPUcc.AddEvalKey(std::move(kskEval));

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;

        HIP_CHECK(hipDeviceSynchronize());

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);

        for (int i = 0; i < 1; ++i) {
            GPUct1.copy(GPUct1_);

            CKKS::Ciphertext::clearOpRecord();

            FIDESlib::CKKS::Bootstrap(GPUct1, slots, false);

            CKKS::Ciphertext::printOpRecord();
        }

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c2);

        GetOpenFHECipherText(cResGPU, raw_res1);

        auto FHE = std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(cc->GetScheme()->m_FHE);

        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;

        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

TEST_P(OpenFHEBootstrapTest, OpenFHEBootstrapDense) {
    CKKS::DeregisterAllContexts();
    for (auto& i : cached_cc) {
        i.second.first->ClearEvalAutomorphismKeys();
        i.second.first->ClearEvalMultKeys();
        if (std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE))
            std::dynamic_pointer_cast<lbcrypto::FHECKKSRNS>(i.second.first->GetScheme()->m_FHE)->m_bootPrecomMap.clear();
    }

    cc->Enable(lbcrypto::PKE);
    cc->Enable(lbcrypto::KEYSWITCH);
    cc->Enable(lbcrypto::LEVELEDSHE);
    cc->Enable(lbcrypto::ADVANCEDSHE);
    cc->Enable(lbcrypto::FHE);
    std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;
    cc->EvalMultKeyGen(keys.secretKey);

    FIDESlib::CKKS::RawParams raw_param = FIDESlib::CKKS::GetRawParams(cc);
    FIDESlib::CKKS::Context& cc_ = GPUcc;
    cc_ = CKKS::GenCryptoContextGPU(fideslibParams.adaptTo(raw_param), devices);
    FIDESlib::CKKS::ContextData& GPUcc = *cc_;
    GPUcc.batch = 100;

    std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
    std::vector<double> x2 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };

    int slots = GPUcc.N / 2;

    lbcrypto::Plaintext ptxt1 = cc->MakeCKKSPackedPlaintext(x1, 1, GPUcc.L - 1, nullptr, slots);
    lbcrypto::Plaintext ptxt2 = cc->MakeCKKSPackedPlaintext(x1, 1, 0, nullptr, slots);

    std::cout << "Input x1: " << ptxt1 << std::endl;

    auto c1 = cc->Encrypt(keys.publicKey, ptxt1);
    auto c2 = cc->Encrypt(keys.publicKey, ptxt2);

    FIDESlib::CKKS::RawCipherText raw1 = FIDESlib::CKKS::GetRawCipherText(cc, c1);

    FIDESlib::CKKS::Ciphertext GPUct1_(cc_, raw1);

    lbcrypto::Plaintext result;
    std::cout << "Setup Bootstrap" << std::endl;

    cc->EvalBootstrapSetup(
        { 3, 3 }, { 16, 16 }, slots, 0, true, false, lbcrypto::GetMultiplicativeDepthByCoeffVector(GPUcc.GetCoeffsChebyshev(), false) + GPUcc.GetDoubleAngleIts());

    std::cout << "Generate keys" << std::endl;
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    FIDESlib::CKKS::AddBootstrapPrecomputation(cc, keys, slots, cc_);

    auto cAdd = cc->EvalBootstrap(c1);

    std::cout << cAdd->GetLevel() << "\n";
    cc->Decrypt(keys.secretKey, cAdd, &result);

    std::cout << "Result " << result;

    FIDESlib::CKKS::KeySwitchingKey kskEval(cc_);
    FIDESlib::CKKS::RawKeySwitchKey rawKskEval = FIDESlib::CKKS::GetEvalKeySwitchKey(keys);
    kskEval.Initialize(rawKskEval);
    GPUcc.AddEvalKey(std::move(kskEval));

    for (int batch : FIDESlib::Testing::batch_configs) {
        fideslibParams.batch = batch;
        std::cout << "Batch " << batch << std::endl;
        GPUcc.batch = batch;
        HIP_CHECK(hipDeviceSynchronize());

        FIDESlib::CKKS::Ciphertext GPUct1(cc_);
        GPUct1.copy(GPUct1_);

        for (int i = 0; i < 1; ++i) {
            GPUct1.copy(GPUct1_);

            for (int j = 0; j < 1; ++j) {
                CKKS::Ciphertext GPUct_aux(cc_);
                GPUct_aux.copy(GPUct1);
                HIP_CHECK(hipDeviceSynchronize());
                FIDESlib::CKKS::Bootstrap(GPUct_aux, slots, false);
                hipDeviceSynchronize();
                GPUct1.copy(GPUct_aux);
            }
        }

        FIDESlib::CKKS::RawCipherText raw_res1;
        GPUct1.store(raw_res1);
        auto cResGPU(c2);

        GetOpenFHECipherText(cResGPU, raw_res1);

        lbcrypto::Plaintext resultGPU;
        cc->Decrypt(keys.secretKey, cResGPU, &resultGPU);

        std::cout << "Levels: " << cResGPU->GetLevel() << std::endl;
        std::cout << "Result GPU " << resultGPU;

        HipCheckErrorMod;
        ASSERT_ERROR_OK(result, resultGPU);

        ASSERT_EQ_CIPHERTEXT(cAdd, cResGPU);

        HipCheckErrorMod;
    }
}

INSTANTIATE_TEST_SUITE_P(OpenFHEBootstrapTests, OpenFHEBootstrapTest, testing::Values(TTALL64BOOT));
}
