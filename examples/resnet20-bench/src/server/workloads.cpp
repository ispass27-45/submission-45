#include "server/workloads.hpp"

namespace resnet20::server {

void RunInference(Session& session, EncryptedResNet& network, Benchmark& benchmark, const DataDir& data, const ResultDir& results) {
    const auto images = session.Upload(data.ImagesFile());

    std::vector<OpenFHECiphertext> host;
    for (const auto& image : images) {
        Ciphertext logits;
        benchmark.Run("infer", 1, [] {}, [&] { logits = network.Infer(image); });
        host.push_back(session.Download(logits));
    }
    WriteCiphertexts(results.LogitsFile(), host);
}

}
