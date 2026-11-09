#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "client/prepare.hpp"
#include "client/verify.hpp"
#include "common/model.hpp"

using namespace logreg;

namespace {

constexpr const char* Usage = "usage: client prepare <csv-dir> <data-dir> [config...]\n"
                              "       client verify  <csv-dir> <data-dir> <config> <result-dir>\n"
                              "       client plain   <csv-dir> <config> [iterations]\n"
                              "       client configs";

int PrepareCommand(const fs::path& csvDir, const fs::path& dataDir, const std::vector<std::string>& names) {
    const Mnist mnist = Mnist::Load(csvDir);
    std::set<std::string> prepared;
    for (const auto& name : names) {
        const Config& config = FindConfig(name);
        const DataDir out(dataDir / config.GetDataName());
        if (prepared.insert(config.GetDataName()).second && !out.IsComplete())
            client::Prepare(config, mnist, out);
    }
    return EXIT_SUCCESS;
}

int VerifyCommand(const fs::path& csvDir, const fs::path& dataDir, const std::string& name, const fs::path& resultDir) {
    const Config& config = FindConfig(name);
    const ResultDir results(resultDir);
    const auto verifications = client::Verify(config, Mnist::Load(csvDir), DataDir(dataDir / config.GetDataName()), results);
    client::WriteReport(results.AccuracyFile(), verifications);

    bool passed = true;
    for (const auto& v : verifications) {
        if (!v.Passed()) {
            std::cerr << name << " " << v.phase << ": accuracy " << v.accuracy << "%, plaintext " << v.plaintextAccuracy << "%\n";
            passed = false;
        }
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

int PlainCommand(const fs::path& csvDir, const std::string& name, size_t iterations) {
    const Mnist mnist = Mnist::Load(csvDir);
    const Packing packing(mnist.train.GetFeatureCount(), Scheme::FromConfig(FindConfig(name)).slots);
    const auto weights = model::Train(mnist.train, packing, iterations);
    std::cout << "plaintext, " << iterations << " iterations: train " << model::Accuracy(model::Predict(mnist.train, weights), mnist.train.labels) << "%, test "
              << model::Accuracy(model::Predict(mnist.test, weights), mnist.test.labels) << "%\n";
    return EXIT_SUCCESS;
}

int Run(const std::vector<std::string>& args) {
    const std::string command = args.empty() ? "" : args[0];
    if (command == "prepare" && args.size() >= 3) {
        std::vector<std::string> names(args.begin() + 3, args.end());
        if (names.empty())
            for (const auto& config : GetConfigs())
                names.push_back(config.name);
        return PrepareCommand(args[1], args[2], names);
    }
    if (command == "verify" && args.size() == 5)
        return VerifyCommand(args[1], args[2], args[3], args[4]);
    if (command == "plain" && (args.size() == 3 || args.size() == 4))
        return PlainCommand(args[1], args[2], args.size() == 4 ? std::stoul(args[3]) : model::ReferenceIterations);
    if (command == "configs" && args.size() == 1) {
        for (const auto& config : GetConfigs())
            std::cout << config.name << '\n';
        return EXIT_SUCCESS;
    }
    std::cerr << Usage << '\n';
    return EXIT_FAILURE;
}

}

int main(int argc, char* argv[]) {
    try {
        return Run({ argv + 1, argv + argc });
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
