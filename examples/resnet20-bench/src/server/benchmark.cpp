#include "server/benchmark.hpp"

#include <chrono>
#include <stdexcept>

namespace resnet20::server {

Benchmark::Benchmark(FidesContext& context, const fs::path& timesFile, BenchmarkOptions options) : m_context(context), m_options(options), m_times(timesFile) {
    if (!m_times)
        throw std::runtime_error("cannot write " + timesFile.string());
    m_times << "phase\tround\tseconds\tops\n";
}

void Benchmark::Run(const std::string& phase, size_t ops, const std::function<void()>& prepare, const std::function<void()>& round) {
    for (size_t r = 0; r < m_options.warmup + m_options.rounds; ++r) {
        prepare();
        m_context->Synchronize();
        const auto start = std::chrono::steady_clock::now();
        round();
        m_context->Synchronize();
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        if (r >= m_options.warmup)
            m_times << phase << '\t' << r - m_options.warmup << '\t' << elapsed.count() << '\t' << ops << std::endl;
    }
}

}
