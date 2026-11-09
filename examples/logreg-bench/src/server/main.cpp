#include <iostream>
#include <string>
#include <vector>

#include "common/config.hpp"
#include "common/storage.hpp"
#include "server/benchmark.hpp"
#include "server/encrypted_model.hpp"
#include "server/session.hpp"
#include "server/workloads.hpp"

using namespace logreg;

namespace {

constexpr const char* Usage = "usage: server <data-dir> <config> <result-dir> [train] [infer] [--warmup N] [--rounds N] [--iterations N]";

struct Options {
    fs::path dataDir;
    std::string config;
    fs::path resultDir;
    bool train = false;
    bool infer = false;
    size_t iterations = 30;
    server::BenchmarkOptions benchmark;
};

Options ParseOptions(const std::vector<std::string>& args) {
    if (args.size() < 3)
        throw std::invalid_argument(Usage);
    Options options{ .dataDir = args[0], .config = args[1], .resultDir = args[2] };
    for (size_t i = 3; i < args.size(); ++i) {
        const std::string& arg = args[i];
        const bool hasValue = i + 1 < args.size();
        if (arg == "train")
            options.train = true;
        else if (arg == "infer")
            options.infer = true;
        else if (arg == "--warmup" && hasValue)
            options.benchmark.warmup = std::stoul(args[++i]);
        else if (arg == "--rounds" && hasValue)
            options.benchmark.rounds = std::stoul(args[++i]);
        else if (arg == "--iterations" && hasValue)
            options.iterations = std::stoul(args[++i]);
        else
            throw std::invalid_argument(Usage);
    }
    if (!options.train && !options.infer)
        options.train = options.infer = true;
    if (options.benchmark.rounds == 0 || options.iterations == 0)
        throw std::invalid_argument("--rounds and --iterations must be positive");
    return options;
}

void Run(const Options& options) {
    const Config& config = FindConfig(options.config);
    const Scheme scheme = Scheme::FromConfig(config);
    const DataDir data(options.dataDir / config.GetDataName());
    const ResultDir results(options.resultDir);
    fs::create_directories(results.GetPath());

    const DataSizes sizes = data.ReadSizes();
    server::Session session(config, data);
    server::EncryptedModel model(session, scheme, Packing(sizes.features, scheme.slots), sizes.train);
    server::Benchmark benchmark(session.GetContext(), results.TimesFile(), options.benchmark);
    const server::Workload workload{ session, model, benchmark, data, results };

    if (options.train)
        server::RunTraining(workload, options.iterations);
    if (options.infer)
        server::RunInference(workload);
}

}

int main(int argc, char* argv[]) {
    try {
        Run(ParseOptions({ argv + 1, argv + argc }));
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
