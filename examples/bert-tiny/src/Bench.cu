#include "Bench.cuh"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

namespace bert_bench {

namespace {

void Require(bool ok, const std::string& action, const fs::path& path) {
    if (!ok)
        throw std::runtime_error("cannot " + action + " " + path.string());
}

}

std::vector<Sample> ReadManifest(const fs::path& manifest) {
    std::ifstream in(manifest);
    Require(static_cast<bool>(in), "read", manifest);
    std::vector<Sample> samples;
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#')
            continue;
        std::stringstream fields(line);
        std::string idx, label, length, file;
        std::getline(fields, idx, ',');
        std::getline(fields, label, ',');
        std::getline(fields, length, ',');
        std::getline(fields, file, ',');
        samples.push_back({ idx, std::stoi(label), std::stoi(length), file });
    }
    Require(!samples.empty(), "read", manifest);
    return samples;
}

void WriteSamples(const fs::path& file, const std::vector<Sample>& samples) {
    std::ofstream out(file);
    out << "idx\tlabel\ttoken_length\tfile\n";
    for (const auto& s : samples)
        out << s.idx << '\t' << s.label << '\t' << s.tokenLength << '\t' << s.file << '\n';
    Require(static_cast<bool>(out), "write", file);
}

std::vector<Sample> ReadSamples(const fs::path& file) {
    std::ifstream in(file);
    Require(static_cast<bool>(in), "read", file);
    std::string header;
    std::getline(in, header);
    std::vector<Sample> samples;
    for (Sample s; in >> s.idx >> s.label >> s.tokenLength >> s.file;)
        samples.push_back(s);
    Require(!samples.empty(), "read", file);
    return samples;
}

void WriteCiphertexts(const fs::path& file, const std::vector<CpuCiphertext>& cts) {
    std::ofstream out(file, std::ios::binary);
    out << cts.size() << '\n';
    for (const auto& ct : cts)
        lbcrypto::Serial::Serialize(ct, out, lbcrypto::SerType::BINARY);
    Require(static_cast<bool>(out), "write", file);
}

std::vector<CpuCiphertext> ReadCiphertexts(const fs::path& file) {
    std::ifstream in(file, std::ios::binary);
    size_t count = 0;
    Require(static_cast<bool>(in >> count) && in.get() == '\n', "read", file);
    std::vector<CpuCiphertext> cts(count);
    for (auto& ct : cts)
        lbcrypto::Serial::Deserialize(ct, in, lbcrypto::SerType::BINARY);
    Require(static_cast<bool>(in), "read", file);
    return cts;
}

FIDESlib::CKKS::EncoderConfiguration MakeConfiguration(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context) {
    const int numSlots = static_cast<int>(context->GetEncodingParams()->GetBatchSize());
    const int blockSize = static_cast<int>(std::sqrt(numSlots));
    return { .numSlots = numSlots, .blockSize = blockSize, .token_length = 63 };
}

std::vector<int32_t> GetRotations(const FIDESlib::CKKS::EncoderConfiguration& conf) {
    auto rotations = FIDESlib::CKKS::GenerateRotationIndices_GPU(conf.blockSize, conf.bStep, conf.bStepAcc);
    rotations.push_back(30608);
    return rotations;
}

void SetupBootstrap(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context, uint32_t slots) {

    const auto raw = FIDESlib::CKKS::GetRawParams(context, FIDESlib::ENCAPS);
    const uint32_t evalModDepth = lbcrypto::GetMultiplicativeDepthByCoeffVector(raw.coefficientsCheby, false) + raw.doubleAngleIts;
    context->EvalBootstrapSetup({ 3, 3 }, { 16, 16 }, slots, 0, true, false, evalModDepth);
}

int GetTopLevel(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context) {
    return static_cast<int>(context->GetCryptoParameters()->GetElementParams()->GetParams().size()) - 1;
}

}
