#ifndef FIDESLIB_BERT_TINY_BENCH_CUH
#define FIDESLIB_BERT_TINY_BENCH_CUH

#include <filesystem>
#include <string>
#include <vector>

#include "utils.cuh"

namespace bert_bench {

namespace fs = std::filesystem;

using CpuCiphertext = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;

struct Sample {
    std::string idx;
    int label;
    int tokenLength;
    std::string file;
};

std::vector<Sample> ReadManifest(const fs::path& manifest);

class Workspace {
  public:
    explicit Workspace(fs::path dir) : m_dir(std::move(dir)) {
    }
    fs::path WeightsDir() const {
        return m_dir / "weights";
    }
    fs::path PretokenizedDir() const {
        return WeightsDir() / "pretokenized";
    }

    fs::path ReferenceFile() const {
        return m_dir / "reference.tsv";
    }
    fs::path DataDir(uint32_t logRing) const {
        return m_dir / "encrypted" / ("n" + std::to_string(logRing));
    }

  private:
    fs::path m_dir;
};

struct DataFiles {
    fs::path dir;
    fs::path Context() const { return dir / "context.bin"; }
    fs::path PublicKey() const { return dir / "public-key.bin"; }
    fs::path SecretKey() const { return dir / "secret-key.bin"; }
    fs::path MultKey() const { return dir / "mult-key.bin"; }
    fs::path RotationKeys() const { return dir / "rotation-keys.bin"; }
    fs::path Samples() const { return dir / "samples.tsv"; }
    fs::path Input(const Sample& s) const { return dir / ("input-" + s.idx + ".bin"); }
};

struct ResultFiles {
    fs::path dir;
    fs::path Times() const { return dir / "times.tsv"; }
    fs::path Logits(const Sample& s) const { return dir / ("logits-" + s.idx + ".bin"); }
    fs::path Classes() const { return dir / "classes.tsv"; }
    fs::path Accuracy() const { return dir / "accuracy.tsv"; }
};

void WriteSamples(const fs::path& file, const std::vector<Sample>& samples);
std::vector<Sample> ReadSamples(const fs::path& file);

void WriteCiphertexts(const fs::path& file, const std::vector<CpuCiphertext>& cts);
std::vector<CpuCiphertext> ReadCiphertexts(const fs::path& file);

FIDESlib::CKKS::EncoderConfiguration MakeConfiguration(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context);

std::vector<int32_t> GetRotations(const FIDESlib::CKKS::EncoderConfiguration& conf);

void SetupBootstrap(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context, uint32_t slots);

int GetTopLevel(const lbcrypto::CryptoContext<lbcrypto::DCRTPoly>& context);

}

#endif
