#include <chrono>
#include <fstream>
#include <optional>

#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include "Bench.cuh"

using namespace bert_bench;
using namespace FIDESlib::CKKS;

namespace {

constexpr const char* Usage = "usage: server <workspace> <log-ring> <result-dir> [--warmup N] [--rounds N]";

constexpr auto Binary = lbcrypto::SerType::BINARY;

void Require(bool ok, const std::string& action, const fs::path& path) {
    if (!ok)
        throw std::runtime_error("cannot " + action + " " + path.string());
}

void SynchronizeDevices() {
    for (int d : devices) {
        HIP_CHECK(hipSetDevice(d));
        HIP_CHECK(hipDeviceSynchronize());
    }
}

struct Options {
    size_t warmup = 1;
    size_t rounds = 3;
};

void Run(const Workspace& workspace, uint32_t logRing, const ResultFiles& results, Options options) {
    const DataFiles data{ workspace.DataDir(logRing) };
    const auto samples = ReadSamples(data.Samples());
    fs::create_directories(results.dir);

    lbcrypto::PublicKey<lbcrypto::DCRTPoly> publicKey;
    Require(lbcrypto::Serial::DeserializeFromFile(data.Context().string(), cc, Binary), "read", data.Context());
    Require(lbcrypto::Serial::DeserializeFromFile(data.PublicKey().string(), publicKey, Binary), "read", data.PublicKey());
    std::ifstream mult(data.MultKey(), std::ios::binary);
    Require(cc->DeserializeEvalMultKey(mult, Binary), "read", data.MultKey());
    std::ifstream rotations(data.RotationKeys(), std::ios::binary);
    Require(cc->DeserializeEvalAutomorphismKey(rotations, Binary), "read", data.RotationKeys());

    EncoderConfiguration conf = MakeConfiguration(cc);
    auto raw = GetRawParams(cc, FIDESlib::ENCAPS);
    Context gpu = GenCryptoContextGPU(params.adaptTo(raw), devices);
    SetupBootstrap(cc, conf.numSlots);
    AddBootstrapPrecomputation(publicKey, conf.numSlots, gpu);
    KeySwitchingKey multKey(gpu);
    auto rawMultKey = GetEvalKeySwitchKey(publicKey);
    multKey.Initialize(rawMultKey);
    gpu->AddEvalKey(std::move(multKey));
    AddRotationKeys(publicKey, gpu, GetRotations(conf));
    if (gpu->param.L != GetTopLevel(cc))
        throw std::runtime_error("GPU and CPU contexts disagree on the top level");

    const auto weights = workspace.WeightsDir().string();
    PtMasks_GPU masks = GetPtMasks_GPU(gpu, cc, conf.numSlots, conf.blockSize, conf.level_matmul + 1);
    PtWeights_GPU layer0 = GetPtWeightsGPU(gpu, publicKey, weights, 0, conf.numSlots, conf.blockSize, conf.rows, conf.cols, conf.level_matmul, conf.num_heads);
    PtWeights_GPU layer1 = GetPtWeightsGPU(gpu, publicKey, weights, 1, conf.numSlots, conf.blockSize, conf.rows, conf.cols, conf.level_matmul, conf.num_heads);
    auto precomp = getMatrixMatrixProductPrecomputations_GPU(gpu, cc, conf.blockSize, conf.bStep, conf.level_matmul, conf.level_matmul, conf.prescale, conf.numSlots);
    auto transpose = getMatrixTransposePrecomputations_GPU(gpu, cc, conf.blockSize, conf.bStep, conf.level_matmul + 1);

    const auto shell = cc->Encrypt(publicKey, cc->MakeCKKSPackedPlaintext(std::vector<double>(conf.numSlots, 0.0)));

    ct_tokens = { { shell } };

    std::ofstream times(results.Times());
    times << "phase\tsample\tround\tseconds\n";
    const size_t blockCols = conf.cols / conf.blockSize;
    for (const Sample& s : samples) {
        const auto inputs = ReadCiphertexts(data.Input(s));
        conf.token_length = s.tokenLength;

        std::optional<std::pair<FIDESlib::CKKS::Ciphertext, FIDESlib::CKKS::Ciphertext>> logits;
        for (size_t r = 0; r < options.warmup + options.rounds; ++r) {

            std::vector<std::vector<FIDESlib::CKKS::Ciphertext>> tokens(inputs.size() / blockCols);
            for (size_t i = 0; i < inputs.size(); ++i)
                tokens[i / blockCols].emplace_back(gpu, GetRawCipherText(cc, inputs[i]));
            SynchronizeDevices();
            const auto start = std::chrono::steady_clock::now();
            tokens = encoder(layer0, precomp, transpose, tokens, masks, conf, 0);
            tokens = encoder(layer1, precomp, transpose, tokens, masks, conf, 1);
            logits.emplace(classifierLogits(tokens, precomp, layer1, masks, conf.numSlots, conf.blockSize, conf.token_length, conf));
            SynchronizeDevices();
            const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
            if (r >= options.warmup)
                times << "infer\t" << s.idx << '\t' << r - options.warmup << '\t' << elapsed.count() << std::endl;
        }
        std::vector<CpuCiphertext> host;
        for (auto* ct : { &logits->first, &logits->second }) {
            RawCipherText out;
            ct->store(out);
            auto cpu = shell->Clone();
            GetOpenFHECipherText(cpu, out);
            host.push_back(cpu);
        }
        WriteCiphertexts(results.Logits(s), host);
    }
}

}

int main(int argc, char* argv[]) {
    try {
        const std::vector<std::string> args(argv + 1, argv + argc);
        if (args.size() < 3)
            throw std::invalid_argument(Usage);
        Options options;
        for (size_t i = 3; i < args.size(); ++i) {
            if (args[i] == "--warmup" && i + 1 < args.size())
                options.warmup = std::stoul(args[++i]);
            else if (args[i] == "--rounds" && i + 1 < args.size())
                options.rounds = std::stoul(args[++i]);
            else
                throw std::invalid_argument(Usage);
        }
        if (options.rounds == 0)
            throw std::invalid_argument("--rounds must be positive");
        init_devices_from_env();
        Run(Workspace(args[0]), std::stoul(args[1]), ResultFiles{ args[2] }, options);
        DeregisterAllContexts();
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
