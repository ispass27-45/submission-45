#ifndef RESNET20_CLIENT_PREPARE_HPP
#define RESNET20_CLIENT_PREPARE_HPP

#include "common/config.hpp"
#include "common/storage.hpp"

namespace resnet20::client {

void Prepare(const Config& config, const Workspace& workspace, size_t images);

}

#endif
