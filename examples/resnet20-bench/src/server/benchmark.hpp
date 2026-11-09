#ifndef RESNET20_SERVER_BENCHMARK_HPP
#define RESNET20_SERVER_BENCHMARK_HPP

#include <fstream>
#include <functional>
#include <string>

#include "common/storage.hpp"

namespace resnet20::server {

struct BenchmarkOptions {
    size_t warmup = 1;
    size_t rounds = 3;
};

class Benchmark {
  public:
    Benchmark(FidesContext& context, const fs::path& timesFile, BenchmarkOptions options);

    void Run(const std::string& phase, size_t ops, const std::function<void()>& prepare, const std::function<void()>& round);

  private:
    FidesContext& m_context;
    BenchmarkOptions m_options;
    std::ofstream m_times;
};

}

#endif
