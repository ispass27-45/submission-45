#include "common/storage.hpp"

#include <fstream>
#include <stdexcept>

#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>

namespace resnet20 {

namespace {

constexpr auto Binary = fideslib::SerType::BINARY;

void Require(bool ok, const std::string& action, const fs::path& path) {
    if (!ok)
        throw std::runtime_error("cannot " + action + " " + path.string());
}

}

void DataDir::WriteImageIndices(const std::vector<size_t>& indices) const {
    std::ofstream out(ImageIndicesFile());
    for (size_t i : indices)
        out << i << '\n';
    Require(static_cast<bool>(out), "write", ImageIndicesFile());
}

std::vector<size_t> DataDir::ReadImageIndices() const {
    std::ifstream in(ImageIndicesFile());
    Require(static_cast<bool>(in), "read", ImageIndicesFile());
    std::vector<size_t> indices;
    for (size_t i; in >> i;)
        indices.push_back(i);
    Require(!indices.empty(), "read", ImageIndicesFile());
    return indices;
}

void WriteCiphertexts(const fs::path& path, const std::vector<OpenFHECiphertext>& ciphertexts) {
    std::ofstream out(path, std::ios::binary);
    out << ciphertexts.size() << '\n';
    for (const auto& ct : ciphertexts)
        lbcrypto::Serial::Serialize(ct, out, lbcrypto::SerType::BINARY);
    Require(static_cast<bool>(out), "write", path);
}

std::vector<OpenFHECiphertext> ReadCiphertexts(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    size_t count = 0;
    Require(static_cast<bool>(in >> count) && in.get() == '\n', "read", path);
    std::vector<OpenFHECiphertext> ciphertexts(count);
    for (auto& ct : ciphertexts)
        lbcrypto::Serial::Deserialize(ct, in, lbcrypto::SerType::BINARY);
    Require(static_cast<bool>(in), "read", path);
    return ciphertexts;
}

void WriteContext(const fs::path& path, const FidesContext& context) {
    Require(fideslib::Serial::SerializeToFile(path, context, Binary), "write", path);
}

FidesContext ReadContext(const fs::path& path) {
    FidesContext context;
    Require(fideslib::Serial::DeserializeFromFile(path, context, Binary), "read", path);
    return context;
}

void WritePublicKey(const fs::path& path, const FidesPublicKey& key) {
    Require(fideslib::Serial::SerializeToFile(path, key, Binary), "write", path);
}

FidesPublicKey ReadPublicKey(const fs::path& path) {
    FidesPublicKey key;
    Require(fideslib::Serial::DeserializeFromFile(path, key, Binary), "read", path);
    return key;
}

void WriteSecretKey(const fs::path& path, const FidesSecretKey& key) {
    Require(fideslib::Serial::SerializeToFile(path, key, Binary), "write", path);
}

FidesSecretKey ReadSecretKey(const fs::path& path) {
    FidesSecretKey key;
    Require(fideslib::Serial::DeserializeFromFile(path, key, Binary), "read", path);
    return key;
}

}
