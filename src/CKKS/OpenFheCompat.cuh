#ifndef FIDESLIB_CKKS_OPENFHECOMPAT_CUH
#define FIDESLIB_CKKS_OPENFHECOMPAT_CUH

#include <string>

namespace FIDESlib::CKKS {

bool OpenFheHasFma();

std::string OpenFheFmaFlags();

void CheckOpenFheFpCompat();

}

#endif
