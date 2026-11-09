#ifndef LOGREG_COMMON_STORAGE_HPP
#define LOGREG_COMMON_STORAGE_HPP

#include <filesystem>
#include <vector>

#include <openfhe.h>

#include <fideslib.hpp>

namespace logreg {

namespace fs = std::filesystem;

using OpenFHECiphertext = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using FidesContext = fideslib::CryptoContext<fideslib::DCRTPoly>;
using FidesPublicKey = fideslib::PublicKey<fideslib::DCRTPoly>;
using FidesSecretKey = fideslib::PrivateKey<fideslib::DCRTPoly>;

struct DataSizes {
    size_t features = 0;
    size_t train = 0;
    size_t test = 0;
};

class DataDir {
  public:
    explicit DataDir(fs::path dir) : m_dir(std::move(dir)) {
    }

    const fs::path& GetPath() const {
        return m_dir;
    }

    bool IsComplete() const {
        return fs::exists(SizesFile());
    }

    fs::path ContextFile() const {
        return m_dir / "context.bin";
    }

    fs::path PublicKeyFile() const {
        return m_dir / "public-key.bin";
    }

    fs::path SecretKeyFile() const {
        return m_dir / "secret-key.bin";
    }

    fs::path MultKeyFile() const {
        return m_dir / "mult-key.bin";
    }

    fs::path RotationKeysFile() const {
        return m_dir / "rotation-keys.bin";
    }

    fs::path TrainFeaturesFile() const {
        return m_dir / "train-features.bin";
    }

    fs::path TrainLabelsFile() const {
        return m_dir / "train-labels.bin";
    }

    fs::path InitialWeightsFile() const {
        return m_dir / "initial-weights.bin";
    }

    fs::path TestFeaturesFile() const {
        return m_dir / "test-features.bin";
    }

    fs::path TestWeightsFile() const {
        return m_dir / "test-weights.bin";
    }

    void WriteSizes(const DataSizes& sizes) const;
    DataSizes ReadSizes() const;

  private:
    fs::path SizesFile() const {
        return m_dir / "sizes.txt";
    }

    fs::path m_dir;
};

class ResultDir {
  public:
    explicit ResultDir(fs::path dir) : m_dir(std::move(dir)) {
    }

    const fs::path& GetPath() const {
        return m_dir;
    }

    fs::path TimesFile() const {
        return m_dir / "times.tsv";
    }

    fs::path TrainedWeightsFile() const {
        return m_dir / "trained-weights.bin";
    }

    fs::path PredictionsFile() const {
        return m_dir / "predictions.bin";
    }

    fs::path AccuracyFile() const {
        return m_dir / "accuracy.tsv";
    }

    void WriteIterations(size_t iterations) const;
    size_t ReadIterations() const;

  private:
    fs::path m_dir;
};

void WriteCiphertexts(const fs::path& path, const std::vector<OpenFHECiphertext>& ciphertexts);
std::vector<OpenFHECiphertext> ReadCiphertexts(const fs::path& path);

void WriteContext(const fs::path& path, const FidesContext& context);
FidesContext ReadContext(const fs::path& path);
void WritePublicKey(const fs::path& path, const FidesPublicKey& key);
FidesPublicKey ReadPublicKey(const fs::path& path);
void WriteSecretKey(const fs::path& path, const FidesSecretKey& key);
FidesSecretKey ReadSecretKey(const fs::path& path);

}

#endif
