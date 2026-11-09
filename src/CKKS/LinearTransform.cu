#include "CKKS/Ciphertext.cuh"
#include "CKKS/Context.cuh"
#include "CKKS/LinearTransform.cuh"
#include "CKKS/Plaintext.cuh"
#include "CudaUtils.cuh"

#if defined(__clang__)
#include <experimental/source_location>
using sc = std::experimental::source_location;
#else
#include <source_location>
using sc = std::source_location;
#endif

namespace FIDESlib::CKKS {
template <CiphertextPtr ptrT, PlaintextPtr ptrU>
void DotProductPtInternal(std::vector<std::shared_ptr<Ciphertext>>& result,
    const std::vector<ptrT>& a,
    const std::vector<ptrU>& b,
    const int red_n,
    const int pt_reuse_stride,
    const int pt_different_stride,
    const bool ext) {
    std::vector<RNSPoly*> cts, pts, res;
    cts.reserve(a.size() * 2);
    for (auto& i : a) {
        cts.push_back(&i->c0);
        cts.push_back(&i->c1);
    }
    res.reserve(result.size() * 2);
    for (auto& i : result) {
        res.push_back(&i->c0);
        res.push_back(&i->c1);
    }
    int slots = -1;
    pts.reserve(b.size());
    for (auto& i : b) {
        if (i) {
            if (slots == -1)
                slots = i->slots;
            else
                assert(slots == i->slots);
            pts.push_back(&i->c0);
        } else {
            pts.push_back(nullptr);
        }
    }

    RNSPoly::LTdotProductPtBatch(res, cts, pts, red_n, pt_different_stride, pt_reuse_stride, 1.0, ext, slots);

    for (size_t i = 0; i < result.size(); ++i) {
        result[i]->multMetadata(
            *a[(i / pt_different_stride) * red_n], *b[(i % pt_different_stride + (i / (pt_reuse_stride * pt_different_stride)) * pt_different_stride) * red_n]);
        for (int j = 1; j < red_n; ++j) {
            if (b[(i % pt_different_stride + (i / (pt_reuse_stride * pt_different_stride)) * pt_different_stride) * red_n + j]) {
                result[i]->slots = std::max(result[i]->slots, a[(i / pt_different_stride) * red_n + j]->slots);
                result[i]->slots =
                    std::max(result[i]->slots, b[(i % pt_different_stride + (i / (pt_reuse_stride * pt_different_stride)) * pt_different_stride) * red_n + j]->GetSlots());
            }
        }
    }
}
}

void FIDESlib::CKKS::LinearTransform(Ciphertext& ctxt, int rowSize, int bStep, const std::vector<Plaintext*>& pts, int stride, int offset) {
    HipNvtxRange r(std::string{ sc::current().function_name() });
    assert(pts.size() >= rowSize);
    for (auto i : pts) {
        assert(i != nullptr);
        (void)i;
    }

    Context& cc_ = ctxt.cc_;
    ContextData& cc = ctxt.cc;
    uint32_t gStep = (rowSize + bStep - 1) / bStep;

    if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();
    assert(pts[0]->c0.getLevel() == ctxt.getLevel());
    {
        std::vector<Ciphertext> fastRotation;
        fastRotation.reserve(bStep);
        for (size_t i = fastRotation.size(); i < static_cast<size_t>(bStep); ++i) {
            fastRotation.emplace_back(cc_);
            fastRotation.back().growToLevel(ctxt.getLevel());
            fastRotation.back().dropToLevel(ctxt.getLevel(), true);

        }

        {
            std::vector<Ciphertext*> fastRotationPtr;

            bool ext = true;
            {
                std::vector<int> indexes;
                for (int i = 0; i < bStep; ++i) {
                    fastRotationPtr.push_back(&fastRotation[i]);
                    indexes.push_back(i * stride);
                }

                for (auto& i : pts) {
                    if (!i->c0.isModUp()) {
                        ext = false;
                    }
                }

                ctxt.rotate_hoisted(indexes, fastRotationPtr, ext);
            }

            constexpr bool MODDOWN_HOIST = true;
            constexpr bool ONLY_C1 = true;
            constexpr bool FUSED = true;
            if constexpr (FUSED) {
                assert(rowSize <= pts.size());
                std::vector<Plaintext*> Aptr(bStep * gStep, nullptr);
                for (uint32_t j = 0; j < gStep; ++j) {
                    for (int i = 0; i < bStep; ++i) {
                        if (bStep * j + i < static_cast<uint32_t>(rowSize))
                            Aptr[bStep * j + i] = pts[bStep * j + i];
                    }
                }

                std::vector<std::shared_ptr<Ciphertext>> results;
                results.reserve(gStep);

                for (uint32_t i = 0; i < gStep; ++i) {
                    results.emplace_back(std::make_shared<Ciphertext>(cc_));
                    results.back()->growToLevel(ctxt.getLevel());
                    results.back()->dropToLevel(ctxt.getLevel(), true);
                    results.back()->extend(false);
                }

                for (auto& i : results) {
                    for (uint32_t j = 0; j < i->c0.GPU.size(); ++j) {
                        results[0]->c0.GPU[j].s.wait(i->c0.GPU[j].s);
                        results[0]->c0.GPU[j].s.wait(i->c1.GPU[j].s);
                    }
                }
                {
                    for (auto& i : fastRotationPtr) {
                        for (uint32_t j = 0; j < i->c0.GPU.size(); ++j) {
                            results[0]->c0.GPU[j].s.wait(i->c0.GPU[j].s);
                            results[0]->c0.GPU[j].s.wait(i->c1.GPU[j].s);
                        }
                    }
                }

                DotProductPtInternal<Ciphertext*, Plaintext*>(results, fastRotationPtr, Aptr, bStep, 1, gStep, MODDOWN_HOIST && ext);

                for (auto& i : results) {
                    for (uint32_t j = 0; j < i->c0.GPU.size(); ++j) {
                        i->c0.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                        i->c1.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                    }
                }
                {
                    for (auto& i : fastRotationPtr) {
                        for (uint32_t j = 0; j < i->c0.GPU.size(); ++j) {
                            i->c0.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                            i->c1.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                        }
                    }
                }

                for (uint32_t j = gStep - 1; j < gStep; --j) {
                    if (j != gStep - 1) {

                        results[j]->add(*results[j + 1]);

                        results.pop_back();
                    }

                    if (j > 0) {
                        if ((bStep * stride) % (cc.N / 2) != 0) {
                            if (results[j]->c1.isModUp()) {
                                if (ONLY_C1)
                                    results[j]->c1.moddown(true, false);
                                else
                                    results[j]->modDown(false);
                            }
                            results[j]->rotate((int)bStep * stride, false);

                        }
                    } else if (offset != 0) {
                        if (results[j]->c1.isModUp()) {
                            if (ONLY_C1)
                                results[j]->c1.moddown(true, false);
                            else
                                results[j]->modDown(false);
                        }
                        results[j]->rotate(offset);
                    } else {
                        if (results[j]->c1.isModUp())
                            results[j]->modDown(false);
                    }
                }

                ctxt.copy(*results[0]);
            } else {
                assert(rowSize == pts.size());
                Ciphertext inner(cc_);
                for (uint32_t j = gStep - 1; j < gStep; --j) {
                    int n = 1;

                    for (uint32_t i = 1; i < bStep; i++) {
                        if (bStep * j + i < rowSize) {
                            n++;

                        }
                    }

                    if (fastRotation.at(0).getLevel() > inner.getLevel()) {
                        inner.c0.grow(fastRotation.at(0).getLevel(), false);
                        inner.c1.grow(fastRotation.at(0).getLevel(), false);
                    } else {
                        inner.dropToLevel(fastRotation.at(0).getLevel(), true);
                    }

                    inner.dotProductPt(fastRotation.data(), (Plaintext**)pts.data() + j * bStep, n, ext);

                    if (j == gStep - 1) {
                        ctxt.copy(inner);
                    } else {

                        ctxt.add(inner);
                    }

                    if (j > 0) {
                        if (ctxt.c1.isModUp()) {
                            ctxt.c1.moddown(true, false);
                        }
                        if (stride * bStep % (cc.N / 2) != 0)
                            ctxt.rotate((int)stride * bStep, false);
                    }
                }

                if (offset != 0) {
                    if (ctxt.c1.isModUp()) {
                        ctxt.c1.moddown(true, false);
                    }
                    ctxt.rotate(offset, true);
                } else {
                    if (ctxt.c1.isModUp()) {
                        ctxt.modDown(false);
                    }
                }
            }
        }
    }
}

void FIDESlib::CKKS::ConvolutionTransform(Ciphertext& ctxt, int rowSize, int bStep, const std::vector<Plaintext*>& pts, int stride, const std::vector<int>& indexes, uint32_t gStep) {
    assert(pts.size() >= rowSize);
    for (auto i : pts) {
        assert(i != nullptr);
        (void)i;
    }
    Context& cc_ = ctxt.cc_;

    if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();

    constexpr uint32_t INTERNAL_GSTEP = 8;

    uint32_t blockCount = (gStep + INTERNAL_GSTEP - 1) / INTERNAL_GSTEP;

    {
        std::vector<Ciphertext> fastRotation;
        fastRotation.reserve(bStep);
        for (size_t i = fastRotation.size(); i < static_cast<size_t>(bStep); ++i) {
            fastRotation.emplace_back(cc_);
            fastRotation.back().growToLevel(ctxt.getLevel());
            fastRotation.back().extend(false);
        }

        {
            std::vector<Ciphertext*> fastRotationPtr;

            bool ext = true;
            {
                for (int i = 0; i < bStep; ++i) {
                    fastRotationPtr.push_back(&fastRotation[i]);
                }

                if (bStep == 1)
                    ext = false;
                for (auto& i : pts) {
                    if (!i->c0.isModUp()) {
                        ext = false;
                    }
                }

                ctxt.rotate_hoisted(indexes, fastRotationPtr, ext);
            }

            constexpr bool MODDOWN_HOIST = true;

            assert(rowSize == pts.size());

            std::vector<std::shared_ptr<Ciphertext>> blockResults;
            blockResults.reserve(blockCount);

            for (uint32_t blockIdx = 0; blockIdx < blockCount; ++blockIdx) {
                uint32_t blockStart = blockIdx * INTERNAL_GSTEP;
                uint32_t blockEnd = std::min(blockStart + INTERNAL_GSTEP, gStep);
                uint32_t currentBlockGStep = blockEnd - blockStart;

                std::vector<Plaintext*> Aptr(bStep * currentBlockGStep, nullptr);
                for (uint32_t j = 0; j < currentBlockGStep; ++j) {
                    for (int i = 0; i < bStep; ++i) {
                        uint32_t globalIdx = bStep * (blockStart + j) + i;
                        if (globalIdx < static_cast<uint32_t>(rowSize))
                            Aptr[bStep * j + i] = pts[globalIdx];
                    }
                }

                std::vector<std::shared_ptr<Ciphertext>> results;
                results.reserve(currentBlockGStep);
                for (uint32_t i = 0; i < currentBlockGStep; ++i) {
                    results.emplace_back(std::make_shared<Ciphertext>(cc_));
                    results.back()->growToLevel(ctxt.getLevel());
                    results.back()->extend(false);
                }
                for (auto& i : results) {
                    for (size_t j = 0; j < i->c0.GPU.size(); ++j) {
                        results[0]->c0.GPU[j].s.wait(i->c0.GPU[j].s);
                        results[0]->c0.GPU[j].s.wait(i->c1.GPU[j].s);
                    }
                }

                for (auto& i : fastRotationPtr) {
                    for (size_t j = 0; j < i->c0.GPU.size(); ++j) {
                        results[0]->c0.GPU[j].s.wait(i->c0.GPU[j].s);
                        results[0]->c0.GPU[j].s.wait(i->c1.GPU[j].s);
                    }
                }

                DotProductPtInternal<Ciphertext*, Plaintext*>(results, fastRotationPtr, Aptr, bStep, 1, static_cast<int>(currentBlockGStep), MODDOWN_HOIST && ext);

                for (auto& i : results) {
                    for (size_t j = 0; j < i->c0.GPU.size(); ++j) {
                        i->c0.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                        i->c1.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                    }
                }

                for (uint32_t j = 0; j < currentBlockGStep; ++j) {
                    int rotation = (int)stride * (currentBlockGStep - j);
                    if (ctxt.normalyzeIndex(rotation) != 0)
                        results[j]->rotate(rotation, true);
                }

                std::shared_ptr<Ciphertext> blockAccumulated = std::make_shared<Ciphertext>(cc_);
                blockAccumulated->growToLevel(ctxt.getLevel());

                if (currentBlockGStep % 2 == 0) {
                    uint32_t activeStep = currentBlockGStep;
                    while (activeStep > 1) {
                        for (uint32_t j = 0; j < activeStep / 2; ++j) {
                            if (results[j]->c0.isModUp())
                                results[j + activeStep / 2]->extend();
                            results[j]->add(*results[j + activeStep / 2]);
                        }
                        activeStep /= 2;
                    }
                    blockAccumulated->copy(*results[0]);
                } else {
                    for (uint32_t j = 0; j < currentBlockGStep; ++j) {
                        if (j == 0) {
                            blockAccumulated->copy(*results[0]);
                        } else {
                            if (blockAccumulated->c0.isModUp())
                                results[j]->extend();
                            blockAccumulated->add(*results[j]);
                        }
                    }
                }

                blockResults.push_back(blockAccumulated);
            }

            if (blockCount > 1) {
                int baseRotation = INTERNAL_GSTEP * stride;

                for (uint32_t blockIdx = 0; blockIdx < blockCount - 1; ++blockIdx) {
                    int totalBlocks = blockCount - 1 - blockIdx;
                    int rotation = totalBlocks * baseRotation;

                    if (ctxt.normalyzeIndex(rotation) != 0) {
                        blockResults[blockIdx]->rotate(rotation, true);
                    }
                }

                if (blockCount % 2 == 0) {
                    uint32_t activeCount = blockCount;
                    while (activeCount > 1) {
                        for (uint32_t j = 0; j < activeCount / 2; ++j) {
                            if (blockResults[j]->c0.isModUp())
                                blockResults[j + activeCount / 2]->extend();
                            blockResults[j]->add(*blockResults[j + activeCount / 2]);
                        }
                        activeCount /= 2;
                    }
                } else {
                    for (uint32_t j = 1; j < blockCount; ++j) {
                        if (blockResults[0]->c0.isModUp())
                            blockResults[j]->extend();
                        blockResults[0]->add(*blockResults[j]);
                    }
                }
            }

            if (blockResults[0]->c1.isModUp())
                blockResults[0]->modDown(false);

            ctxt.copy(*blockResults[0]);
        }
    }
}

void FIDESlib::CKKS::SpecialConvolutionTransform(Ciphertext& ctxt,
    int rowSize,
    int bStep,
    const std::vector<Plaintext*>& pts,
    Plaintext& mask,
    int stride,
    int maskRotationStride,
    const std::vector<int>& indexes,
    uint32_t gStep) {
    assert(pts.size() >= rowSize);
    for (auto i : pts) {
        assert(i != nullptr);
        (void)i;
    }
    Context& cc_ = ctxt.cc_;

    if (ctxt.NoiseLevel == 2)
        ctxt.rescaleInternal();

    constexpr uint32_t INTERNAL_GSTEP = 8;

    uint32_t blockCount = (gStep + INTERNAL_GSTEP - 1) / INTERNAL_GSTEP;

    {
        std::vector<Ciphertext> fastRotation;
        fastRotation.reserve(bStep);
        for (size_t i = fastRotation.size(); i < static_cast<uint32_t>(bStep); ++i) {
            fastRotation.emplace_back(cc_);
            fastRotation.back().growToLevel(ctxt.getLevel());
            fastRotation.back().extend(false);
        }

        {
            std::vector<Ciphertext*> fastRotationPtr;

            bool ext = true;
            {
                for (int i = 0; i < bStep; ++i) {
                    fastRotationPtr.push_back(&fastRotation[i]);
                }

                if (bStep == 1)
                    ext = false;
                for (auto& i : pts) {
                    if (!i->c0.isModUp()) {
                        ext = false;
                    }
                }

                ctxt.rotate_hoisted(indexes, fastRotationPtr, ext);
            }

            constexpr bool MODDOWN_HOIST = true;

            assert(rowSize == pts.size());

            std::vector<std::shared_ptr<Ciphertext>> blockResults;
            blockResults.reserve(blockCount);

            for (uint32_t blockIdx = 0; blockIdx < blockCount; ++blockIdx) {
                uint32_t blockStart = blockIdx * INTERNAL_GSTEP;
                uint32_t blockEnd = std::min(blockStart + INTERNAL_GSTEP, gStep);
                uint32_t currentBlockGStep = blockEnd - blockStart;

                std::vector<Plaintext*> Aptr(bStep * currentBlockGStep, nullptr);
                for (uint32_t j = 0; j < currentBlockGStep; ++j) {
                    for (int i = 0; i < bStep; ++i) {
                        uint32_t globalIdx = bStep * (blockStart + j) + i;
                        if (globalIdx < static_cast<uint32_t>(rowSize))
                            Aptr[bStep * j + i] = pts[globalIdx];
                    }
                }

                std::vector<std::shared_ptr<Ciphertext>> results;
                results.reserve(currentBlockGStep);
                for (uint32_t i = 0; i < currentBlockGStep; ++i) {
                    results.emplace_back(std::make_shared<Ciphertext>(cc_));
                    results.back()->growToLevel(ctxt.getLevel());
                    results.back()->extend(false);
                }
                for (auto& i : results) {
                    for (size_t j = 0; j < i->c0.GPU.size(); ++j) {
                        results[0]->c0.GPU[j].s.wait(i->c0.GPU[j].s);
                        results[0]->c0.GPU[j].s.wait(i->c1.GPU[j].s);
                    }
                }

                for (auto& i : fastRotationPtr) {
                    for (size_t j = 0; j < i->c0.GPU.size(); ++j) {
                        results[0]->c0.GPU[j].s.wait(i->c0.GPU[j].s);
                        results[0]->c0.GPU[j].s.wait(i->c1.GPU[j].s);
                    }
                }

                DotProductPtInternal<Ciphertext*, Plaintext*>(results, fastRotationPtr, Aptr, bStep, 1, static_cast<int>(currentBlockGStep), MODDOWN_HOIST && ext);

                for (auto& i : results) {
                    for (size_t j = 0; j < i->c0.GPU.size(); ++j) {
                        i->c0.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                        i->c1.GPU[j].s.wait(results[0]->c0.GPU[j].s);
                    }
                }

                for (uint32_t j = 0; j < currentBlockGStep; ++j) {
                    std::shared_ptr<Ciphertext> temp = std::make_shared<Ciphertext>(cc_);
                    temp->copy(*results[j]);

                    results[j]->rotate(maskRotationStride, true);
                    temp->add(*results[j]);

                    results[j]->rotate(maskRotationStride, true);
                    temp->add(*results[j]);

                    temp->multPt(mask, false);

                    results[j] = temp;

                    int rotation = (int)stride * (currentBlockGStep - j);
                    if (ctxt.normalyzeIndex(rotation) != 0)
                        results[j]->rotate(rotation, true);
                }

                std::shared_ptr<Ciphertext> blockAccumulated = std::make_shared<Ciphertext>(cc_);
                blockAccumulated->growToLevel(ctxt.getLevel());

                if (currentBlockGStep % 2 == 0) {
                    uint32_t activeStep = currentBlockGStep;
                    while (activeStep > 1) {
                        for (uint32_t j = 0; j < activeStep / 2; ++j) {
                            if (results[j]->c0.isModUp())
                                results[j + activeStep / 2]->extend();
                            results[j]->add(*results[j + activeStep / 2]);
                        }
                        activeStep /= 2;
                    }
                    blockAccumulated->copy(*results[0]);
                } else {
                    for (uint32_t j = 0; j < currentBlockGStep; ++j) {
                        if (j == 0) {
                            blockAccumulated->copy(*results[0]);
                        } else {
                            if (blockAccumulated->c0.isModUp())
                                results[j]->extend();
                            blockAccumulated->add(*results[j]);
                        }
                    }
                }

                blockResults.push_back(blockAccumulated);
            }

            if (blockCount > 1) {
                int baseRotation = INTERNAL_GSTEP * stride;

                for (uint32_t blockIdx = 0; blockIdx < blockCount - 1; ++blockIdx) {
                    int totalBlocks = blockCount - 1 - blockIdx;
                    int rotation = totalBlocks * baseRotation;

                    if (ctxt.normalyzeIndex(rotation) != 0) {
                        blockResults[blockIdx]->rotate(rotation, true);
                    }
                }

                if (blockCount % 2 == 0) {
                    uint32_t activeCount = blockCount;
                    while (activeCount > 1) {
                        for (uint32_t j = 0; j < activeCount / 2; ++j) {
                            if (blockResults[j]->c0.isModUp())
                                blockResults[j + activeCount / 2]->extend();
                            blockResults[j]->add(*blockResults[j + activeCount / 2]);
                        }
                        activeCount /= 2;
                    }
                } else {
                    for (uint32_t j = 1; j < blockCount; ++j) {
                        if (blockResults[0]->c0.isModUp())
                            blockResults[j]->extend();
                        blockResults[0]->add(*blockResults[j]);
                    }
                }
            }

            if (blockResults[0]->c1.isModUp())
                blockResults[0]->modDown(false);

            ctxt.copy(*blockResults[0]);
            ctxt.rescaleInternal();
        }
    }
}

std::vector<int> FIDESlib::CKKS::GetConvolutionTransformRotationIndices(int rowSize, int bStep, int stride, uint32_t gStep) {
    std::vector<int> res;

    constexpr uint32_t INTERNAL_GSTEP = 8;

    uint32_t maxIntra = std::min(gStep, INTERNAL_GSTEP);
    for (uint32_t k = 1; k < maxIntra; ++k) {
        res.push_back(stride * k);
    }

    uint32_t blockCount = (gStep + INTERNAL_GSTEP - 1) / INTERNAL_GSTEP;
    if (blockCount > 1) {
        int baseRotation = INTERNAL_GSTEP * stride;
        for (uint32_t k = 1; k < blockCount; ++k) {
            res.push_back(baseRotation * k);
        }
    }

    return res;
}

namespace FIDESlib::CKKS {

}

#if 0
void FIDESlib::CKKS::LinearTransformSpecial(FIDESlib::CKKS::Ciphertext& ctxt1,
                                            FIDESlib::CKKS::Ciphertext& ctxt2,
                                            FIDESlib::CKKS::Ciphertext& ctxt3,
                                            int rowSize,
                                            int bStep,
                                            std::vector<Plaintext*> pts1,
                                            std::vector<Plaintext*> pts2,
                                            int stride,
                                            int stride3)
{
    constexpr bool PRINT = false;
    if constexpr (PRINT)
        std::cout << std::endl << "LinearTransformSpecial ";

    if constexpr (PRINT)
    {
        std::cout << "ctxt1 ";
        for (auto& j : ctxt1.c0.GPU)
            for (auto& k : j.limb)
            {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
        for (auto& j : ctxt1.c0.GPU)
            for (auto& k : j.SPECIALlimb)
            {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
    }

    if constexpr (PRINT)
    {
        std::cout << "ctxt2 ";
        for (auto& j : ctxt2.c0.GPU)
            for (auto& k : j.limb)
            {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
        for (auto& j : ctxt2.c0.GPU)
            for (auto& k : j.SPECIALlimb)
            {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
    }

    if constexpr (PRINT)
    {
        std::cout << "ctxt3 ";
        for (auto& j : ctxt3.c0.GPU)
            for (auto& k : j.limb)
            {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
        for (auto& j : ctxt3.c0.GPU)
            for (auto& k : j.SPECIALlimb)
            {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
    }

    HipNvtxRange r(std::string{sc::current().function_name()});
    assert(pts1.size() >= rowSize);
    for (auto i : pts1)
    {
        assert(i != nullptr);
    }
    assert(pts2.size() >= rowSize);

    Context& cc_ = ctxt1.cc_;
    ContextData& cc = ctxt1.cc;
    uint32_t gStep = ceil(static_cast<double>(rowSize) / bStep);

    if (ctxt1.NoiseLevel == 2)
        ctxt1.rescaleInternal();
    if (ctxt2.NoiseLevel == 2)
        ctxt2.rescaleInternal();
    if (ctxt3.NoiseLevel == 2)
        ctxt3.rescaleInternal();

    std::vector<Ciphertext> fastRotation;

    for (int i = fastRotation.size(); i < (bStep - 1) * 3; ++i)
        fastRotation.emplace_back(cc_);

    std::vector<Ciphertext*> fastRotationPtr2;
    std::vector<Ciphertext*> fastRotationPtr1;
    std::vector<int> indexes;
    for (int i = 1; i < bStep; ++i)
    {
        fastRotationPtr1.push_back(&fastRotation[i - 1]);
        fastRotationPtr2.push_back(&fastRotation[(bStep - 1) + i - 1]);
        indexes.push_back(i * stride);
    }

    ctxt1.rotate_hoisted(indexes, fastRotationPtr1, false);
    ctxt2.rotate_hoisted(indexes, fastRotationPtr2, false);

    std::vector<Ciphertext*> fastRotationPtr3;
    std::vector<int> indexes3;
    std::vector<KeySwitchingKey*> keys3;
    for (int i = 1; i < bStep; ++i)
    {
        fastRotationPtr3.push_back(&fastRotation[2 * (bStep - 1) + i - 1]);
        indexes3.push_back(i * stride3);
    }

    Ciphertext result(cc_);
    Ciphertext inner(cc_);
    Ciphertext aux(cc_);

    if ((gStep - 1) * bStep * (rowSize - 1) != 0)
        ctxt3.rotate((gStep - 1) * bStep * (rowSize - 1), true);

    for (uint32_t j = gStep - 1; j < gStep; --j)
    {
        inner.multPt(ctxt1, *pts1[bStep * j], false);
        if (bStep * j != 0)
            inner.addMultPt(ctxt2, *pts2[bStep * j], true);
        inner.mult(ctxt3, false, false);

        if constexpr (PRINT)
        {
            std::cout << "inner " << bStep * j << " ";
            for (auto& j : inner.c0.GPU)
                for (auto& k : j.limb)
                {
                    SWITCH(k, printThisLimb(1));
                }
            std::cout << std::endl;
            for (auto& j : inner.c0.GPU)
                for (auto& k : j.SPECIALlimb)
                {
                    SWITCH(k, printThisLimb(1));
                }
            std::cout << std::endl;
        }

        for (uint32_t i = 1; i < bStep; i++)
        {
            if (bStep * j + i < rowSize)
            {
                if (i == 1)
                {
                    int size = std::min((int)bStep - 1, (int)(rowSize - (bStep * j + i)));
                    if (size < bStep - 1)
                    {
                        auto keys3_ = keys3;
                        auto indexes3_ = indexes3;
                        auto fastRotationPtr3_ = fastRotationPtr3;

                        keys3_.resize(size);
                        indexes3_.resize(size);
                        fastRotationPtr3_.resize(size);

                        ctxt3.rotate_hoisted(indexes3_, fastRotationPtr3_, false);
                    }
                    else
                    {
                        ctxt3.rotate_hoisted(indexes3, fastRotationPtr3, false);
                    }
                }
                aux.multPt(fastRotation[i - 1], *pts1[bStep * j + i], false);
                aux.addMultPt(fastRotation[(bStep - 1) + i - 1], *pts2[bStep * j + i], true);
                aux.mult(fastRotation[2 * (bStep - 1) + i - 1], false, false);
                if constexpr (PRINT)
                {
                    std::cout << "inner " << bStep * j + i << " ";
                    for (auto& j : aux.c0.GPU)
                        for (auto& k : j.limb)
                        {
                            SWITCH(k, printThisLimb(1));
                        }
                    std::cout << std::endl;
                    for (auto& j : aux.c0.GPU)
                        for (auto& k : j.SPECIALlimb)
                        {
                            SWITCH(k, printThisLimb(1));
                        }
                    std::cout << std::endl;
                }
                inner.add(aux);
            }
        }

        if (j == gStep - 1)
        {
            result.copy(inner);
        }
        else
        {
            result.add(inner);
        }
        result.modDown(false);
        if (j > 0)
        {
            result.rotate(stride * bStep, false);
            ctxt3.rotate(-bStep * (rowSize - 1), true);
        }
    }

    ctxt1.copy(result);
    HipCheckErrorModNoSync;
}
#else
void FIDESlib::CKKS::LinearTransformSpecial(FIDESlib::CKKS::Ciphertext& ctxt1,
    FIDESlib::CKKS::Ciphertext& ctxt2,
    FIDESlib::CKKS::Ciphertext& ctxt3,
    int rowSize,
    int bStep,
    std::vector<Plaintext*> pts1,
    std::vector<Plaintext*> pts2,
    int stride,
    int stride3) {
    constexpr bool PRINT = false;
    if constexpr (PRINT)
        std::cout << std::endl << "LinearTransformSpecial ";

    if constexpr (PRINT) {
        std::cout << "ctxt1 ";
        for (auto& j : ctxt1.c0.GPU)
            for (auto& k : j.limb) {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
        for (auto& j : ctxt1.c0.GPU)
            for (auto& k : j.SPECIALlimb) {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
    }

    if constexpr (PRINT) {
        std::cout << "ctxt2 ";
        for (auto& j : ctxt2.c0.GPU)
            for (auto& k : j.limb) {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
        for (auto& j : ctxt2.c0.GPU)
            for (auto& k : j.SPECIALlimb) {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
    }

    if constexpr (PRINT) {
        std::cout << "ctxt3 ";
        for (auto& j : ctxt3.c0.GPU)
            for (auto& k : j.limb) {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
        for (auto& j : ctxt3.c0.GPU)
            for (auto& k : j.SPECIALlimb) {
                SWITCH(k, printThisLimb(1));
            }
        std::cout << std::endl;
    }

    HipNvtxRange r(std::string{ sc::current().function_name() });
    assert(pts1.size() >= rowSize);
    for (auto i : pts1) {
        assert(i != nullptr);
        (void)i;
    }
    assert(pts2.size() >= rowSize);

    Context& cc_ = ctxt1.cc_;
    ContextData& cc = ctxt1.cc;
    uint32_t gStep = (rowSize + bStep - 1) / bStep;

    if (ctxt1.NoiseLevel == 2)
        ctxt1.rescaleInternal();
    if (ctxt2.NoiseLevel == 2)
        ctxt2.rescaleInternal();
    if (ctxt3.NoiseLevel == 2)
        ctxt3.rescaleInternal();

    std::vector<Ciphertext> fastRotation;

    for (int i = fastRotation.size(); i < (bStep - 1) * 4 + 1; ++i)
        fastRotation.emplace_back(cc_);

    std::vector<Ciphertext*> fastRotationPtr2;
    std::vector<Ciphertext*> fastRotationPtr1;
    std::vector<int> indexes;
    for (int i = 1; i < bStep; ++i) {
        fastRotationPtr1.push_back(&fastRotation[i - 1]);
        fastRotationPtr2.push_back(&fastRotation[(bStep - 1) + i - 1]);
        indexes.push_back(i * stride);
    }

    ctxt1.rotate_hoisted(indexes, fastRotationPtr1, false);
    ctxt2.rotate_hoisted(indexes, fastRotationPtr2, false);

    std::vector<Ciphertext*> fastRotationPtr3;
    std::vector<int> indexes3;
    std::vector<KeySwitchingKey*> keys3;
    for (int i = 1; i < bStep; ++i) {
        fastRotationPtr3.push_back(&fastRotation[2 * (bStep - 1) + i - 1]);
        indexes3.push_back(i * stride3);
    }

    std::vector<Ciphertext*> zeroRot_andFastRotationPtr3;
    zeroRot_andFastRotationPtr3.push_back(&ctxt3);
    for (int i = 1; i < bStep; ++i) {
        zeroRot_andFastRotationPtr3.push_back(fastRotationPtr3[i - 1]);
    }

    std::vector<Ciphertext*> auxVector;
    for (int i = 0; i < bStep; ++i) {
        auxVector.push_back(&fastRotation[3 * (bStep - 1) + i]);
    }

    Ciphertext result(cc_);

    Ciphertext aux(cc_);

    if ((gStep - 1) * bStep * (rowSize - 1) != 0)
        ctxt3.rotate((gStep - 1) * bStep * (rowSize - 1), true);

    for (uint32_t j = gStep - 1; j < gStep; --j) {
        auxVector[0]->multPt(ctxt1, *pts1[bStep * j], false);
        if (bStep * j != 0)
            auxVector[0]->addMultPt(ctxt2, *pts2[bStep * j], false);

        for (uint32_t i = 1; i < static_cast<uint32_t>(bStep); i++) {
            if (bStep * j + i < static_cast<uint32_t>(rowSize)) {
                if (i == 1) {
                    int size = std::min((int)bStep - 1, (int)(rowSize - (bStep * j + i)));
                    if (size < bStep - 1) {
                        auto keys3_ = keys3;
                        auto indexes3_ = indexes3;
                        auto fastRotationPtr3_ = fastRotationPtr3;

                        keys3_.resize(size);
                        indexes3_.resize(size);
                        fastRotationPtr3_.resize(size);

                        ctxt3.rotate_hoisted(indexes3_, fastRotationPtr3_, false);
                    } else {
                        ctxt3.rotate_hoisted(indexes3, fastRotationPtr3, false);
                    }
                }
                auxVector[i]->multPt(*fastRotationPtr1[i - 1], *pts1[bStep * j + i], false);
                auxVector[i]->addMultPt(*fastRotationPtr2[i - 1], *pts2[bStep * j + i], false);

            }
        }

        aux.dotProduct(auxVector, zeroRot_andFastRotationPtr3, true);

        if (j == gStep - 1) {
            result.copy(aux);
        } else {
            result.add(aux);
        }
        if (j > 0) {
            if (result.c1.isModUp())
                result.c1.moddown();
            result.rotate(stride * bStep, false);
            ctxt3.rotate(-bStep * (rowSize - 1), true);
        } else {
            result.modDown();
        }
    }

    result.NoiseFactor = cc.param.ScalingFactorRealBig[result.getLevel() - 1] * cc.param.ModReduceFactor[result.getLevel()];
    result.rescaleInternal();
    result.NoiseFactor = cc.param.ScalingFactorRealBig[result.getLevel()];
    ctxt1.copy(result);
    HipCheckErrorModNoSync;
}
#endif

std::vector<int> FIDESlib::CKKS::GetLinearTransformRotationIndices(int bStep, int stride, int offset) {
    std::vector<int> res(bStep + (offset != 0));
    for (int i = 1; i <= bStep; ++i)
        res[i - 1] = i * stride;
    if (offset != 0)
        res[bStep] = offset;
    return res;
}

std::vector<int> FIDESlib::CKKS::GetLinearTransformPlaintextRotationIndices(int rowSize, int bStep, int stride, int offset) {
    std::vector<int> res(rowSize);
    uint32_t gStep = ceil(static_cast<double>(rowSize) / bStep);

    for (uint32_t j = 0; j < gStep; j++) {
        for (int i = 0; i < bStep; ++i) {
            if (i + j * bStep < static_cast<uint32_t>(rowSize))
                res[i + j * bStep] = -bStep * j * stride - offset;
        }
    }
    return res;
}

void FIDESlib::CKKS::LinearTransformSpecialPt(FIDESlib::CKKS::Ciphertext& ctxt1,
    FIDESlib::CKKS::Ciphertext& ctxt2,
    FIDESlib::CKKS::Plaintext& ptxt,
    int rowSize,
    int bStep,
    std::vector<Plaintext*> pts1,
    std::vector<Plaintext*> pts2,
    int stride,
    int stride3) {
    HipNvtxRange r(std::string{ sc::current().function_name() });
    assert(pts1.size() >= rowSize);
    for (auto i : pts1) {
        assert(i != nullptr);
        (void)i;
    }
    assert(pts2.size() >= rowSize);

    Context& cc_ = ctxt1.cc_;
    ContextData& cc = ctxt1.cc;
    uint32_t gStep = ceil(static_cast<double>(rowSize) / bStep);

    if (ctxt1.NoiseLevel == 2)
        ctxt1.rescaleInternal();
    if (ctxt2.NoiseLevel == 2)
        ctxt2.rescaleInternal();

    std::vector<Ciphertext> fastRotation;

    for (int i = fastRotation.size(); i < (bStep - 1) * 2; ++i)
        fastRotation.emplace_back(cc_);

    std::vector<Ciphertext*> fastRotationPtr1;
    std::vector<Ciphertext*> fastRotationPtr2;
    std::vector<int> indexes;
    for (int i = 1; i < bStep; ++i) {
        fastRotationPtr1.push_back(&fastRotation[i - 1]);
        fastRotationPtr2.push_back(&fastRotation[(bStep - 1) + i - 1]);
        indexes.push_back(i * stride);
    }

    ctxt1.rotate_hoisted(indexes, fastRotationPtr1, false);
    ctxt2.rotate_hoisted(indexes, fastRotationPtr2, false);

    std::vector<Plaintext> fastRotation3;
    for (int i = 0; i < bStep - 1; ++i)
        fastRotation3.emplace_back(cc_);

    std::vector<Plaintext*> fastRotationPtr3;
    std::vector<int> indexes3;
    for (int i = 1; i < bStep; ++i) {
        fastRotationPtr3.push_back(&fastRotation3[i - 1]);
        indexes3.push_back(i * stride3);
    }

    Ciphertext result(cc_);
    Ciphertext inner(cc_);
    Ciphertext aux(cc_);

    if ((gStep - 1) * bStep * (rowSize - 1) != 0)
        ptxt.automorph((gStep - 1) * bStep * (rowSize - 1));

    for (uint32_t j = gStep - 1; j < gStep; --j) {
        inner.multPt(ctxt1, *pts1[bStep * j], false);
        if (bStep * j != 0)
            inner.addMultPt(ctxt2, *pts2[bStep * j], false);

        inner.multPt(ptxt, false, true);
        for (uint32_t i = 1; i < static_cast<uint32_t>(bStep); i++) {
            if (bStep * j + i < static_cast<uint32_t>(rowSize)) {
                if (i == 1) {
                    int size = std::min((int)bStep - 1, (int)(rowSize - (bStep * j + i)));
                    if (size < bStep - 1) {

                        auto indexes3_ = indexes3;

                        indexes3_.resize(size);

                        ptxt.rotate_hoisted(indexes3_, fastRotationPtr3);
                    } else {

                        ptxt.rotate_hoisted(indexes3, fastRotationPtr3);
                    }
                }
                aux.multPt(fastRotation[i - 1], *pts1[bStep * j + i], false);
                aux.addMultPt(fastRotation[(bStep - 1) + i - 1], *pts2[bStep * j + i], false);

                aux.multPt(fastRotation3[i - 1], false, true);

                inner.add(aux);
            }
        }

        if (j == gStep - 1) {
            result.copy(inner);
        } else {
            result.add(inner);
        }
        if (j > 0) {
            result.rotate(stride * bStep, true);
            ptxt.automorph(-bStep * (rowSize - 1));
        }
    }

    result.NoiseFactor = cc.param.ScalingFactorRealBig[result.getLevel() - 1] * cc.param.ModReduceFactor[result.getLevel()];
    result.rescaleInternal();

    result.NoiseFactor = cc.param.ScalingFactorRealBig[result.getLevel()];

    ctxt1.copy(result);
}
