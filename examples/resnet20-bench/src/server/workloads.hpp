#ifndef RESNET20_SERVER_WORKLOADS_HPP
#define RESNET20_SERVER_WORKLOADS_HPP

#include "common/storage.hpp"
#include "server/benchmark.hpp"
#include "server/encrypted_resnet.hpp"
#include "server/session.hpp"

namespace resnet20::server {

void RunInference(Session& session, EncryptedResNet& network, Benchmark& benchmark, const DataDir& data, const ResultDir& results);

}

#endif
