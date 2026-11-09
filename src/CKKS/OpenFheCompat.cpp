#include "CKKS/OpenFheCompat.cuh"

#include <openfhe.h>

#include <cstdlib>
#include <iostream>
#include <mutex>
#include <stdexcept>

namespace FIDESlib::CKKS {
namespace {

std::string DetectOpenFheFmaFlags() {
    std::string flags;
    [[maybe_unused]] auto add = [&flags](const char* what) {
        if (!flags.empty())
            flags += ", ";
        flags += what;
    };

#ifdef WITH_NATIVEOPT
    add("OpenFHE WITH_NATIVEOPT (-march=native)");
#endif

#ifdef FIDESLIB_OPENFHE_FMA_FLAGS
    add("OpenFHE flags: " FIDESLIB_OPENFHE_FMA_FLAGS);
#endif

#ifdef __FMA__
    add("FIDESlib compiled with __FMA__");
#endif

    return flags;
}

std::once_flag probeOnce;

}

bool OpenFheHasFma() {
    return !DetectOpenFheFmaFlags().empty();
}

std::string OpenFheFmaFlags() {
    return DetectOpenFheFmaFlags();
}

void CheckOpenFheFpCompat() {
    std::call_once(probeOnce, [] {
        const std::string flags = DetectOpenFheFmaFlags();
        if (flags.empty())
            return;

        const std::string message =
            "FIDESlib: the linked OpenFHE was built with FMA-enabled floating-point codegen [" +
            flags +
            "]. FIDESlib reproduces OpenFHE's Chebyshev / functional-bootstrapping arithmetic "
            "bit-for-bit, which requires identical non-FMA codegen: with FMA enabled the CPU "
            "reference and the GPU path disagree in the last bits (value-correct but not "
            "bit-exact). Rebuild/install OpenFHE with -DWITH_NATIVEOPT=OFF (the default) and "
            "without -mfma/-mavx2/-mavx512f. Set FIDESLIB_ALLOW_OPENFHE_FMA=1 to downgrade this "
            "to a warning.";

        const char* allow = std::getenv("FIDESLIB_ALLOW_OPENFHE_FMA");
        if (allow != nullptr && std::string(allow) != "0") {
            std::cerr << "WARNING: " << message << std::endl;
            return;
        }
        throw std::runtime_error(message);
    });
}

}
