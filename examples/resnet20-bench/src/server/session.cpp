#include "server/session.hpp"

#include <fstream>
#include <stdexcept>

#include "CKKS/Context.cuh"

namespace resnet20::server {

Session::Session(const Config& config, const DataDir& data) : m_context(ReadContext(data.ContextFile())), m_publicKey(ReadPublicKey(data.PublicKeyFile())) {
    std::ifstream mult(data.MultKeyFile(), std::ios::binary);
    if (!m_context->DeserializeEvalMultKey(mult, fideslib::SerType::BINARY))
        throw std::runtime_error("cannot read " + data.MultKeyFile().string());
    std::ifstream rotations(data.RotationKeysFile(), std::ios::binary);
    if (!m_context->DeserializeEvalAutomorphismKey(rotations, fideslib::SerType::BINARY))
        throw std::runtime_error("cannot read " + data.RotationKeysFile().string());

    m_context->SetDevices(config.devices);
    m_context->SetAutoLoadCiphertexts(true);
    m_context->EvalBootstrapSetup(Parameters::LevelBudget, Parameters::BsgsDims, Parameters::Slots, 0);
    m_context->LoadContext(m_publicKey);
}

Session::~Session() {
    FIDESlib::CKKS::DeregisterAllContexts();
}

std::vector<Ciphertext> Session::Upload(const fs::path& path) {
    std::vector<Ciphertext> ciphertexts;
    for (auto& host : ReadCiphertexts(path)) {
        auto ct = std::make_shared<fideslib::CiphertextImpl<fideslib::DCRTPoly>>(FidesContext(m_context));
        ct->cpu = host;
        m_context->LoadCiphertext(ct);
        ciphertexts.push_back(ct);
    }
    return ciphertexts;
}

OpenFHECiphertext Session::Download(const Ciphertext& ct) {
    ct->EnsureUpToDateCPUCopy();
    return std::any_cast<OpenFHECiphertext>(ct->cpu);
}

}
