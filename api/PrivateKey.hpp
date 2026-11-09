#ifndef API_PRIVATEKEY_HPP
#define API_PRIVATEKEY_HPP

#include <any>
#include <memory>

namespace fideslib {

template <typename T> class PrivateKeyImpl;

template <typename T> using PrivateKey = std::shared_ptr<PrivateKeyImpl<T>>;

template <> class PrivateKeyImpl<DCRTPoly> {
  public:
    PrivateKeyImpl() = default;
    ~PrivateKeyImpl() = default;

    PrivateKeyImpl(const PrivateKeyImpl&);
    PrivateKeyImpl& operator=(const PrivateKeyImpl&) = delete;

    PrivateKeyImpl(PrivateKeyImpl&&) = delete;
    PrivateKeyImpl& operator=(PrivateKeyImpl&&) = delete;

    std::any pimpl;
};
}

#endif
