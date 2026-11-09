#include <fstream>
#include <map>

#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

#include "Bench.cuh"

using namespace bert_bench;
using namespace FIDESlib::CKKS;

namespace {

constexpr const char* Usage = "usage: client prepare <workspace> <log-ring> [--samples N|all]\n"
                              "       client verify  <workspace> <log-ring> <result-dir>";

constexpr auto Binary = lbcrypto::SerType::BINARY;

void Require(bool ok, const std::string& action, const fs::path& path) {
    if (!ok)
        throw std::runtime_error("cannot " + action + " " + path.string());
}

int Prepare(const Workspace& workspace, uint32_t logRing, size_t count) {
    auto samples = ReadManifest(workspace.PretokenizedDir() / "manifest.txt");
    if (count && count < samples.size())
        samples.resize(count);
    const DataFiles data{ workspace.DataDir(logRing) };
    fs::remove_all(data.dir);
    fs::create_directories(data.dir);

    ringDim = logRing;
    create_cpu_context();
    auto keys = cc->KeyGen();
    auto conf = MakeConfiguration(cc);
    const uint32_t slots = conf.numSlots;
    cc->EvalMultKeyGen(keys.secretKey);
    cc->EvalRotateKeyGen(keys.secretKey, GetRotations(conf));
    SetupBootstrap(cc, slots);
    cc->EvalBootstrapKeyGen(keys.secretKey, slots);

    FIDESlib::CKKS::GenBootstrapKeys(keys, static_cast<int>(slots), true);

    Require(lbcrypto::Serial::SerializeToFile(data.Context().string(), cc, Binary), "write", data.Context());
    Require(lbcrypto::Serial::SerializeToFile(data.PublicKey().string(), keys.publicKey, Binary), "write", data.PublicKey());
    Require(lbcrypto::Serial::SerializeToFile(data.SecretKey().string(), keys.secretKey, Binary), "write", data.SecretKey());
    std::ofstream mult(data.MultKey(), std::ios::binary);
    Require(cc->SerializeEvalMultKey(mult, Binary), "write", data.MultKey());
    std::ofstream rotations(data.RotationKeys(), std::ios::binary);
    Require(cc->SerializeEvalAutomorphismKey(rotations, Binary), "write", data.RotationKeys());

    const int level = GetTopLevel(cc) - conf.level_matmul;
    for (const auto& s : samples) {
        std::vector<std::vector<double>> embeddings;
        load_weights((workspace.PretokenizedDir() / s.file).string(), embeddings, conf.rows, conf.cols);
        const auto blocks = extractAndLinearizeMatrix(embeddings, conf.numSlots, conf.blockSize, conf.blockSize);
        std::vector<CpuCiphertext> flat;
        for (const auto& row : EncryptMatrix(blocks, keys.publicKey, level))
            flat.insert(flat.end(), row.begin(), row.end());
        WriteCiphertexts(data.Input(s), flat);
    }
    WriteSamples(data.Samples(), samples);
    std::cout << "prepared " << samples.size() << " samples in " << data.dir.string() << '\n';
    return EXIT_SUCCESS;
}

struct Reference {
    int pred;
    double logit0, logit1;
};

std::map<std::string, Reference> ReadReference(const fs::path& file) {
    std::ifstream in(file);
    Require(static_cast<bool>(in), "read", file);
    std::string header;
    std::getline(in, header);
    std::map<std::string, Reference> ref;
    std::string idx;
    int label;
    Reference r;
    while (in >> idx >> label >> r.pred >> r.logit0 >> r.logit1)
        ref[idx] = r;
    return ref;
}

int Verify(const Workspace& workspace, uint32_t logRing, const fs::path& resultDir) {
    const DataFiles data{ workspace.DataDir(logRing) };
    const ResultFiles results{ resultDir };
    const auto samples = ReadSamples(data.Samples());
    const auto reference = ReadReference(workspace.ReferenceFile());

    lbcrypto::CryptoContext<lbcrypto::DCRTPoly> context;
    lbcrypto::PrivateKey<lbcrypto::DCRTPoly> secretKey;
    Require(lbcrypto::Serial::DeserializeFromFile(data.Context().string(), context, Binary), "read", data.Context());
    Require(lbcrypto::Serial::DeserializeFromFile(data.SecretKey().string(), secretKey, Binary), "read", data.SecretKey());

    size_t correct = 0, plainCorrect = 0, agreeing = 0, undecodable = 0;
    double maxLogitError = 0;
    std::ofstream classes(results.Classes());
    classes << "idx\tlabel\tplaintext\tencrypted\tlogit0\tlogit1\n";
    for (const auto& s : samples) {
        const Reference& ref = reference.at(s.idx);
        plainCorrect += ref.pred == s.label;
        const auto logits = ReadCiphertexts(results.Logits(s));
        double value[2];
        try {
            for (int k = 0; k < 2; ++k) {
                lbcrypto::Plaintext pt;
                context->Decrypt(secretKey, logits.at(k), &pt);
                value[k] = pt->GetRealPackedValue()[0];
            }
        } catch (const std::exception&) {
            ++undecodable;
            classes << s.idx << '\t' << s.label << '\t' << ref.pred << "\t-1\tnan\tnan\n";
            continue;
        }
        const int pred = value[1] > value[0] ? 1 : 0;
        correct += pred == s.label;
        agreeing += pred == ref.pred;
        maxLogitError = std::max({ maxLogitError, std::abs(value[0] - ref.logit0), std::abs(value[1] - ref.logit1) });
        classes << s.idx << '\t' << s.label << '\t' << ref.pred << '\t' << pred << '\t' << value[0] << '\t' << value[1] << '\n';
    }
    const double n = static_cast<double>(samples.size());
    std::ofstream out(results.Accuracy());
    out << "samples\tagreeing\tundecodable\tmax_logit_error\taccuracy\tplaintext_accuracy\n"
        << samples.size() << '\t' << agreeing << '\t' << undecodable << '\t' << maxLogitError << '\t' << 100.0 * correct / n << '\t'
        << 100.0 * plainCorrect / n << '\n';
    Require(static_cast<bool>(out), "write", results.Accuracy());
    if (undecodable == 0)
        return EXIT_SUCCESS;
    std::cerr << undecodable << " of " << samples.size() << " samples do not decode\n";
    return EXIT_FAILURE;
}

int Run(const std::vector<std::string>& args) {
    const std::string command = args.empty() ? "" : args[0];
    if (command == "prepare" && (args.size() == 3 || (args.size() == 5 && args[3] == "--samples"))) {
        const size_t count = args.size() == 5 ? (args[4] == "all" ? 0 : std::stoul(args[4])) : 2;
        return Prepare(Workspace(args[1]), std::stoul(args[2]), count);
    }
    if (command == "verify" && args.size() == 4)
        return Verify(Workspace(args[1]), std::stoul(args[2]), args[3]);
    std::cerr << Usage << '\n';
    return EXIT_FAILURE;
}

}

int main(int argc, char* argv[]) {
    try {
        return Run({ argv + 1, argv + argc });
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
