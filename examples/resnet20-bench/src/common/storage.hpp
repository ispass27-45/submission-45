#ifndef RESNET20_COMMON_STORAGE_HPP
#define RESNET20_COMMON_STORAGE_HPP

#include <filesystem>
#include <vector>

#include <openfhe.h>

#include <fideslib.hpp>

namespace resnet20 {

namespace fs = std::filesystem;

using OpenFHECiphertext = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;
using FidesContext = fideslib::CryptoContext<fideslib::DCRTPoly>;
using FidesPublicKey = fideslib::PublicKey<fideslib::DCRTPoly>;
using FidesSecretKey = fideslib::PrivateKey<fideslib::DCRTPoly>;

class Workspace {
  public:
    explicit Workspace(fs::path dir) : m_dir(std::move(dir)) {
    }

    fs::path CifarTestFile() const {
        return m_dir / "cifar" / "test_batch.bin";
    }

    fs::path ModelFile() const {
        return m_dir / "model" / "model.bin";
    }

    fs::path ReferenceFile() const {
        return m_dir / "model" / "reference.bin";
    }

    fs::path EncryptedDir(const std::string& dataName) const {
        return m_dir / "encrypted" / dataName;
    }

  private:
    fs::path m_dir;
};

class DataDir {
  public:
    explicit DataDir(fs::path dir) : m_dir(std::move(dir)) {
    }

    const fs::path& GetPath() const {
        return m_dir;
    }

    bool IsComplete() const {
        return fs::exists(ImageIndicesFile());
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

    fs::path ImagesFile() const {
        return m_dir / "images.bin";
    }

    void WriteImageIndices(const std::vector<size_t>& indices) const;
    std::vector<size_t> ReadImageIndices() const;

  private:
    fs::path ImageIndicesFile() const {
        return m_dir / "image-indices.txt";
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

    fs::path LogitsFile() const {
        return m_dir / "logits.bin";
    }

    fs::path AccuracyFile() const {
        return m_dir / "accuracy.tsv";
    }

    fs::path ClassesFile() const {
        return m_dir / "classes.tsv";
    }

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
