#ifndef API_GENCRYPTOCONTEXT_HPP
#define API_GENCRYPTOCONTEXT_HPP

#include "CCParams.hpp"
#include "CryptoContext.hpp"

namespace fideslib {

CryptoContext<DCRTPoly> GenCryptoContext(CCParams<CryptoContextCKKSRNS>& params);
}

#endif
