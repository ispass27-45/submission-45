#ifndef GPUCKKS_COEFFSTOSLOTS_CUH
#define GPUCKKS_COEFFSTOSLOTS_CUH
#include "forwardDefs.cuh"

namespace FIDESlib::CKKS {
void EvalLinearTransform(Ciphertext& ctxt, int slots, bool decode);

void EvalCoeffsToSlots(Ciphertext& ctxt, int slots, bool decode);
}
#endif
