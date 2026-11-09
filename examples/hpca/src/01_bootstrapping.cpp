#include <fideslib.hpp>

#include <iostream>

using namespace fideslib;

int main() {

	uint32_t multDepth = 25;

	uint32_t ring_dim = 1 << 12;

	uint32_t batchSize = 8;

	ScalingTechnique rescaleTech = FLEXIBLEAUTO;

	uint32_t dcrtBits = 59;
	uint32_t firstMod = 60;
	uint32_t dnum	  = 3;

	CCParams<CryptoContextCKKSRNS> parameters;
	parameters.SetSecurityLevel(SecurityLevel::HEStd_NotSet);
	parameters.SetRingDim(ring_dim);
	parameters.SetMultiplicativeDepth(multDepth);
	parameters.SetScalingModSize(dcrtBits);
	parameters.SetScalingTechnique(rescaleTech);
	parameters.SetFirstModSize(firstMod);
	parameters.SetKeySwitchTechnique(HYBRID);
	parameters.SetNumLargeDigits(dnum);
	parameters.SetBatchSize(batchSize);

	parameters.SetDevices({ 0 });
	parameters.SetPlaintextAutoload(false);
	parameters.SetCiphertextAutoload(true);

	CryptoContext<DCRTPoly> cc = GenCryptoContext(parameters);

	cc->Enable(PKE);
	cc->Enable(KEYSWITCH);
	cc->Enable(LEVELEDSHE);
	cc->Enable(ADVANCEDSHE);
	cc->Enable(FHE);

	std::cout << "CKKS scheme is using ring dimension " << cc->GetRingDimension() << std::endl << std::endl;

	auto keys = cc->KeyGen();

	cc->EvalMultKeyGen(keys.secretKey);

	std::vector<uint32_t> level_budget = { 2, 2 };
	std::vector<uint32_t> bsgs		   = { 0, 0 };

	cc->EvalBootstrapSetup(level_budget, bsgs, batchSize, 0);
	cc->EvalBootstrapKeyGen(keys.secretKey, batchSize);

	cc->LoadContext(keys.publicKey);

	std::vector<double> x1 = { 0.25, 0.5, 0.75, 1.0, 2.0, 3.0, 4.0, 5.0 };
	uint32_t noise_scale   = 1;
	Plaintext ptxt1		   = cc->MakeCKKSPackedPlaintext(x1, noise_scale, multDepth - 1);
	std::cout << std::endl << "==== Bootstrap ====" << std::endl;
	std::cout << "Number of levels before bootstrapping: " << ptxt1->GetLevel() << std::endl;
	std::cout << "Original input: " << ptxt1;
	auto c1 = cc->Encrypt(keys.publicKey, ptxt1);

	cc->Synchronize();
	auto start						   = std::chrono::high_resolution_clock::now();
	auto ciphertextAfter			   = cc->EvalBootstrap(c1);
	cc->Synchronize();
	auto end						   = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "Bootstrapping time: " << diff.count() << " s" << std::endl;

	std::cout << "Number of levels after bootstrapping: " << ciphertextAfter->GetLevel() << std::endl;

	Plaintext result;
	cc->Decrypt(keys.secretKey, ciphertextAfter, &result);
	result->SetLength(batchSize);

	std::cout << "Bootstrapped result: " << result << std::endl;

	return 0;
}
