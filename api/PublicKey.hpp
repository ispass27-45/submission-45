#ifndef API_PUBLICKEY_HPP
#define API_PUBLICKEY_HPP

#include <any>
#include <memory>

#include "Definitions.hpp"

namespace fideslib {

template <typename T> class PublicKeyImpl;

template <typename T> using PublicKey = std::shared_ptr<PublicKeyImpl<T>>;

template <> class PublicKeyImpl<DCRTPoly> {
  public:
    PublicKeyImpl() = default;
    ~PublicKeyImpl() = default;

    PublicKeyImpl(const PublicKeyImpl&);
    PublicKeyImpl& operator=(const PublicKeyImpl&) = delete;

    PublicKeyImpl(PublicKeyImpl&&) = delete;
    PublicKeyImpl& operator=(PublicKeyImpl&&) = delete;

    std::any pimpl;
};
}
#endif
