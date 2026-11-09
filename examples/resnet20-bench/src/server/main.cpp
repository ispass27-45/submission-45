#include <iostream>
#include <string>
#include <vector>

#include "common/config.hpp"
#include "common/model.hpp"
#include "common/storage.hpp"
#include "server/benchmark.hpp"
#include "server/encrypted_resnet.hpp"
#include "server/session.hpp"
#include "server/workloads.hpp"

using namespace resnet20;

namespace {

constexpr const char* Usage = "usage: server <workspace> <config> <result-dir> [--warmup N] [--rounds N]";

struct Options {
    fs::path workspace;
    std::string config;
    fs::path resultDir;
    server::BenchmarkOptions benchmark;
};

Options ParseOptions(const std::vector<std::string>& args) {
    if (args.size() < 3)
        throw std::invalid_argument(Usage);
    Options options{ .workspace = args[0], .config = args[1], .resultDir = args[2] };
    for (size_t i = 3; i < args.size(); ++i) {
        const std::string& arg = args[i];
        const bool hasValue = i + 1 < args.size();
        if (arg == "--warmup" && hasValue)
            options.benchmark.warmup = std::stoul(args[++i]);
        else if (arg == "--rounds" && hasValue)
            options.benchmark.rounds = std::stoul(args[++i]);
        else
            throw std::invalid_argument(Usage);
    }
    if (options.benchmark.rounds == 0)
        throw std::invalid_argument("--rounds must be positive");
    return options;
}

void Run(const Options& options) {
    const Config& config = FindConfig(options.config);
    const Workspace workspace(options.workspace);
    const Model model = Model::Load(workspace.ModelFile());
    const Scheme scheme = Scheme::FromConfig(config, model.GetReluDegree());
    const DataDir data(workspace.EncryptedDir(scheme.GetDataName()));
    const ResultDir results(options.resultDir);
    fs::create_directories(results.GetPath());

    server::Session session(config, data);
    server::EncryptedResNet network(session, model, scheme);
    server::Benchmark benchmark(session.GetContext(), results.TimesFile(), options.benchmark);
    server::RunInference(session, network, benchmark, data, results);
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
