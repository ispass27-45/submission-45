#ifndef RESNET20_CLIENT_VERIFY_HPP
#define RESNET20_CLIENT_VERIFY_HPP

#include "common/config.hpp"
#include "common/storage.hpp"

namespace resnet20::client {

struct Verification {
    size_t images;

    size_t agreeing;

    size_t undecodable;
    double maxLogitError;
    double accuracy;
    double plaintextAccuracy;
    double floatAccuracy;

    bool Passed() const {
        return accuracy >= plaintextAccuracy - 0.5;
    }
};

Verification Verify(const Config& config, const Workspace& workspace, const ResultDir& results);

void WriteReport(const fs::path& path, const Verification& verification);

}

#endif
