#ifndef LOGREG_CLIENT_PREPARE_HPP
#define LOGREG_CLIENT_PREPARE_HPP

#include "common/config.hpp"
#include "common/dataset.hpp"
#include "common/storage.hpp"

namespace logreg::client {

void Prepare(const Config& config, const Mnist& mnist, const DataDir& out);

}

#endif
