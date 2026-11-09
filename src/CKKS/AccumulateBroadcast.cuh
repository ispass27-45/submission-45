#ifndef ACCUMULATEBROADCAST_CUH
#define ACCUMULATEBROADCAST_CUH
#include "CKKS/Ciphertext.cuh"
#include <vector>

namespace FIDESlib::CKKS {

std::vector<int> GetAccumulateRotationIndices(const int bStep, const int stride, const int size);

std::vector<int> GetbroadcastRotationIndices(const int bStep, const int initsize, const int outsize);

void Accumulate(Ciphertext& ctxt, const int bStep, const int stride, const int size, const int startFactor = 1);

void Broadcast(Ciphertext& ctxt, const int bStep, const int initsize, const int outsize);
}
#endif
