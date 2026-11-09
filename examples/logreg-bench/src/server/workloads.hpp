#ifndef LOGREG_SERVER_WORKLOADS_HPP
#define LOGREG_SERVER_WORKLOADS_HPP

#include "common/storage.hpp"
#include "server/benchmark.hpp"
#include "server/encrypted_model.hpp"
#include "server/session.hpp"

namespace logreg::server {

struct Workload {
    Session& session;
    EncryptedModel& model;
    Benchmark& benchmark;
    const DataDir& data;
    const ResultDir& results;
};

void RunTraining(const Workload& workload, size_t iterations);

void RunInference(const Workload& workload);

}

#endif
