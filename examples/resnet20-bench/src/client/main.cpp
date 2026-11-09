#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "client/prepare.hpp"
#include "client/verify.hpp"
#include "common/model.hpp"

using namespace resnet20;

namespace {

constexpr const char* Usage = "usage: client prepare <workspace> [--images N] [config...]\n"
                              "       client verify  <workspace> <config> <result-dir>\n"
                              "       client configs";

constexpr size_t DefaultImages = 8;

int PrepareCommand(const Workspace& workspace, size_t images, const std::vector<std::string>& names) {
    const Model model = Model::Load(workspace.ModelFile());
    std::set<std::string> prepared;
    for (const auto& name : names) {
        const Config& config = FindConfig(name);
        const Scheme scheme = Scheme::FromConfig(config, model.GetReluDegree());
        const DataDir data(workspace.EncryptedDir(scheme.GetDataName()));
        if (prepared.insert(scheme.GetDataName()).second && !(data.IsComplete() && data.ReadImageIndices().size() == images))
            client::Prepare(config, workspace, images);
    }
    return EXIT_SUCCESS;
}

int VerifyCommand(const Workspace& workspace, const std::string& name, const fs::path& resultDir) {
    const ResultDir results(resultDir);
    const auto v = client::Verify(FindConfig(name), workspace, results);
    client::WriteReport(results.AccuracyFile(), v);
    if (v.Passed())
        return EXIT_SUCCESS;
    std::cerr << name << ": accuracy " << v.accuracy << "%, plaintext " << v.plaintextAccuracy << "%, " << v.agreeing << " of " << v.images
              << " images classified as in the clear, " << v.undecodable << " undecodable, max logit error " << v.maxLogitError << '\n';
    return EXIT_FAILURE;
}

int Run(const std::vector<std::string>& args) {
    const std::string command = args.empty() ? "" : args[0];
    if (command == "prepare" && args.size() >= 2) {
        size_t images = DefaultImages;
        std::vector<std::string> names;
        for (size_t i = 2; i < args.size(); ++i) {
            if (args[i] == "--images" && i + 1 < args.size())
                images = std::stoul(args[++i]);
            else
                names.push_back(args[i]);
        }
        if (names.empty())
            for (const auto& config : GetConfigs())
                names.push_back(config.name);
        return PrepareCommand(Workspace(args[1]), images, names);
    }
    if (command == "verify" && args.size() == 4)
        return VerifyCommand(Workspace(args[1]), args[2], args[3]);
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
