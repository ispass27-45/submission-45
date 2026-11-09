#ifndef LOGREG_CLIENT_VERIFY_HPP
#define LOGREG_CLIENT_VERIFY_HPP

#include <string>
#include <vector>

#include "common/config.hpp"
#include "common/dataset.hpp"
#include "common/storage.hpp"

namespace logreg::client {

struct Verification {
    std::string phase;
    double maxError;
    double accuracy;
    double plaintextAccuracy;

    bool Passed() const;
};

std::vector<Verification> Verify(const Config& config, const Mnist& mnist, const DataDir& data, const ResultDir& results);

void WriteReport(const fs::path& path, const std::vector<Verification>& verifications);

}

#endif
