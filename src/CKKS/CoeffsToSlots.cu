#include "CKKS/BootstrapPrecomputation.cuh"
#include "CKKS/Ciphertext.cuh"
#include "CKKS/CoeffsToSlots.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/LinearTransform.cuh"
#include "CKKS/Plaintext.cuh"
#include <ranges>
#include <vector>

#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;
#else
#include <source_location>
using sc = std::source_location;
#endif

using namespace FIDESlib::CKKS;

constexpr bool BATCHED = false;

void FIDESlib::CKKS::EvalLinearTransform(Ciphertext& ctxt, int slots, bool decode) {
    HipNvtxRange r(std::string{ sc::current().function_name() });

    ContextData& cc = ctxt.cc;

    if constexpr (BATCHED) {

    } else {

        int bStep = cc.GetBootPrecomputation(slots).LT.bStep;
        int gStep = slots / bStep;
        std::vector<Plaintext>& A = decode ? cc.GetBootPrecomputation(slots).LT.invA : cc.GetBootPrecomputation(slots).LT.A;
        std::vector<Plaintext*> Aptr(slots, nullptr);
        for (uint32_t j = 0; j < static_cast<uint32_t>(gStep); ++j) {
            for (uint32_t i = 0; i < static_cast<uint32_t>(bStep); ++i) {
                if (bStep * j + i < static_cast<uint32_t>(slots))
                    Aptr[bStep * j + i] = &(A[bStep * j + i]);
            }
        }
        LinearTransform(ctxt, slots, bStep, Aptr, 1, 0);
    }
}

void FIDESlib::CKKS::EvalCoeffsToSlots(Ciphertext& ctxt, int slots, bool decode) {
    HipNvtxRange r(std::string{ sc::current().function_name() });
    constexpr bool PRINT = false;

    ContextData& cc = ctxt.cc;

    if constexpr (PRINT) {
        HIP_CHECK(hipDeviceSynchronize());
        std::cout << "Input stc ";
        for (auto& j : ctxt.c0.GPU) {
            HIP_CHECK(hipSetDevice(j.device));
            for (auto& i : j.limb) {
                SWITCH(i, printThisLimb(1));
            }
        }
        std::cout << std::endl;
        HIP_CHECK(hipDeviceSynchronize());
    }

    if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();

    for (BootstrapPrecomputation::LTstep& step : (decode ? cc.GetBootPrecomputation(slots).StC : cc.GetBootPrecomputation(slots).CtS)) {

        if constexpr (BATCHED) {

        } else {

            {

                assert(step.slots == step.A.size());
                std::vector<Plaintext*> Aptr(step.slots, nullptr);
                for (int j = 0; j < step.gStep; ++j) {
                    for (int i = 0; i < step.bStep; ++i) {
                        if (step.bStep * j + i < step.slots)
                            Aptr[step.bStep * j + i] = &(step.A[step.bStep * j + i]);
                    }
                }

                int stride = step.bStep > 1 ? step.rotIn[1] - step.rotIn[0] : step.rotOut[1];
                int offset = step.rotOut[0];
                if (std::getenv("STS_DEBUG") != nullptr) {
                    static int stepNo = 0;
                    std::cerr << "[EVAL" << (decode ? "StC" : "CtS") << "] step=" << stepNo++
                              << " ctxt.slots=" << ctxt.slots << " nsd=" << ctxt.NoiseLevel << " lvl=" << ctxt.getLevel()
                              << " | step.slots=" << step.slots << " bStep=" << step.bStep << " gStep=" << step.gStep
                              << " stride=" << stride << " offset=" << offset
                              << " pt0.slots=" << (step.A.empty() ? -1 : step.A[0].slots) << "\n";
                }
                {
                    LinearTransform(ctxt, step.slots, step.bStep, Aptr, stride, offset);
                }
            }
        }
    }
}
