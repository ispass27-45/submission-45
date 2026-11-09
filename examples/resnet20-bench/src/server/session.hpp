#ifndef RESNET20_SERVER_SESSION_HPP
#define RESNET20_SERVER_SESSION_HPP

#include <vector>

#include "common/config.hpp"
#include "common/storage.hpp"

namespace resnet20::server {

using Ciphertext = fideslib::Ciphertext<fideslib::DCRTPoly>;

class Session {
  public:
    Session(const Config& config, const DataDir& data);
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;

    FidesContext& GetContext() {
        return m_context;
    }

    std::vector<Ciphertext> Upload(const fs::path& path);

    OpenFHECiphertext Download(const Ciphertext& ct);

  private:
    FidesContext m_context;
    FidesPublicKey m_publicKey;
};

}

#endif
