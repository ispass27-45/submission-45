#ifndef API_KEYPAIR_HPP
#define API_KEYPAIR_HPP

#include "Definitions.hpp"
#include "PrivateKey.hpp"
#include "PublicKey.hpp"

namespace fideslib {

template <typename T> class KeyPair;

template <> class KeyPair<DCRTPoly> {
  public:
    KeyPair() = default;
    ~KeyPair() = default;

    KeyPair(const KeyPair&) = delete;
    KeyPair& operator=(const KeyPair&) = default;

    KeyPair(KeyPair&&) = default;
    KeyPair& operator=(KeyPair&&) = default;

    PublicKey<DCRTPoly> publicKey;
    PrivateKey<DCRTPoly> secretKey;
};
}

#endif
