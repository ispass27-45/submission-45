#ifndef FIDESLIB_CKKS_CONTEXT_CUH
#define FIDESLIB_CKKS_CONTEXT_CUH

#include "ConstantsGPU.cuh"
#include "LimbUtils.cuh"
#include "Parameters.cuh"
#include "RNSPoly.cuh"

#include <array>
#include <cassert>
#include <iostream>
#include <list>

#ifdef NCCL
#include "rccl.h"
#endif

namespace FIDESlib::CKKS {
struct Precomputations {
    std::vector<Constants> constants;
    std::unique_ptr<Global> globals;
    std::map<int, BootstrapPrecomputation> boot;
    std::vector<RNSPoly> auxPoly;
    std::map<std::pair<int, int>, RNSPoly> monomialCache;
#ifdef NCCL
    std::map<int, ncclComm_t*> dev_to_communicator;
#else
    std::map<int, void*> dev_to_communicator;
#endif
    struct KeyPrecomputations {
        std::unique_ptr<KeySwitchingKey> eval_key;
        std::map<int, KeySwitchingKey> rot_keys;
    };

    std::map<KeyHash, KeyPrecomputations> keys;
};

enum RESCALE_TECHNIQUE { NO_RESCALE, FIXEDMANUAL, FIXEDAUTO, FLEXIBLEAUTO, FLEXIBLEAUTOEXT };

extern std::atomic_uint64_t next_uid;

class ContextData {
  public:
    static constexpr const char* loc{ "Context" };
    HipNvtxRange my_range;
    Parameters param;
    Precomputations precom;
    const int logN;
    const int N;
    const RESCALE_TECHNIQUE rescaleTechnique;
    const int& L;
    const int logQ;
    int batch;
    const std::vector<int> GPUid;
    const int& dnum;
    std::vector<std::vector<int>> GPUdigits;
    const std::vector<PrimeRecord>& prime;
    std::vector<std::vector<LimbRecord>> meta;
    const std::vector<int> logQ_d;
    const int& K;
    const int logP;
    const std::vector<PrimeRecord>& specialPrime;

    std::vector<std::vector<LimbRecord>> specialMeta;
    std::vector<std::vector<LimbRecord>> splitSpecialMeta;
    std::vector<std::vector<std::vector<LimbRecord>>> decompMeta;
    std::vector<std::vector<std::vector<LimbRecord>>> digitMeta;
    std::vector<LimbRecord> gatherMeta;

    const std::vector<dim3> limbGPUid;
    const std::vector<int> digitGPUid;

#ifdef NCCL
    ncclUniqueId communicatorID;
    std::vector<ncclComm_t> GPUrank;
#else
    std::vector<int> GPUrank;
#endif

    std::unique_ptr<RNSPoly> key_switch_aux = nullptr;
    std::unique_ptr<RNSPoly> key_switch_aux2 = nullptr;
    std::array<std::unique_ptr<RNSPoly>, 2> moddown_aux = { nullptr };
    std::vector<Stream> top_limb_stream;
    std::vector<uint64_t*> top_limb_buffer;
    std::vector<void*> top_limb_buffer_handle;
    std::vector<VectorGPU<void*>> top_limbptr;

    std::vector<Stream> top_limb_stream2;
    std::vector<uint64_t*> top_limb_buffer2;
    std::vector<void*> top_limb_buffer2_handle;
    std::vector<VectorGPU<void*>> top_limbptr2;

    std::vector<std::vector<Stream>> gatherStream;
    std::vector<std::vector<Stream>> digitStream;
    std::vector<std::vector<std::vector<Stream>>> digitStreamForMemcpyPeer;
    std::vector<std::vector<Stream>> digitStream2;

    bool canP2P = false;
    std::list<uint64_t*> free_limb;

    RNSPoly& getKeySwitchAux();
    RNSPoly& getKeySwitchAux2();
    RNSPoly& getModdownAux(const int num);

    bool isValidPrimeId(const int i) const;
    int splitSpecialStart(int id) const;

  public:
    ContextData(const Parameters& param_, const std::vector<int>& devs, const int secBits = 0);
    ~ContextData();

    uint64_t getPrecomputationsBytes() const;

    uint64_t getAuxBuffersBytes() const;

    static int computeLogQ(const int L, std::vector<PrimeRecord>& primes);

    static const int& validateDnum(const std::vector<int>& GPUid, const int& dnum);

    static std::vector<std::vector<LimbRecord>>
    generateMeta(const std::vector<int>& GPUid, const int dnum, const std::vector<std::vector<int>> digitGPUid, const std::vector<PrimeRecord>& prime, const Parameters& param);

    static std::vector<int> computeLogQ_d(const int dnum, const std::vector<std::vector<LimbRecord>>& meta, const std::vector<PrimeRecord>& prime);

    static const int& computeK(const std::vector<int>& logQ_d, std::vector<PrimeRecord>& Sprimes, Parameters& param);

    static std::vector<std::vector<LimbRecord>>
    generateSpecialMeta(const std::vector<std::vector<LimbRecord>>& meta, const std::vector<PrimeRecord>& specialPrime, const int ID0, const std::vector<int>& GPUid);

    static std::vector<std::vector<std::vector<LimbRecord>>>
    generateDecompMeta(const std::vector<std::vector<LimbRecord>>& meta, const std::vector<std::vector<int>> dnum, const std::vector<int>& vector, int L);

    static std::vector<std::vector<std::vector<LimbRecord>>> generateDigitMeta(const std::vector<std::vector<LimbRecord>>& meta,
        const std::vector<std::vector<LimbRecord>>& splitSpecialMeta,
        const std::vector<LimbRecord>& specialMeta,
        const std::vector<std::vector<int>>& digitGPUid,
        const std::vector<int>& GPUid);

    static std::vector<dim3>
    generateLimbGPUid(const std::vector<std::vector<LimbRecord>>& meta, const int L, const std::vector<std::vector<LimbRecord>>& SPECIALmeta, int K);

    static std::vector<std::vector<int>> generateGPUdigits(const int dnum, const std::vector<int>& devs);
    static std::vector<std::vector<LimbRecord>> generateSplitSpecialMeta(std::vector<LimbRecord>& specialMeta, const std::vector<int> GPUid);
    static std::vector<LimbRecord> generateGatherMeta(const std::vector<std::vector<LimbRecord>>& meta, int L);

  public:
    std::vector<uint64_t> ElemForEvalMult(int level, const double operand, int level_in = -1);
    std::vector<uint64_t> ElemForEvalAddOrSub(const int level, const double operand, const int noise_deg);
    std::vector<double>& GetCoeffsChebyshev();
    int GetDoubleAngleIts();
    void AddBootPrecomputation(int slots, BootstrapPrecomputation&& precomp);
    bool HasBootPrecomputation(int slots);
    BootstrapPrecomputation& GetBootPrecomputation(int slots);
    void AddRotationKey(int index, KeySwitchingKey&& ksk);
    KeySwitchingKey& GetRotationKey(int index, const KeyHash& keyID);
    KeySwitchingKey& GetRotationKey(int index, const KeyHash& keyID, int slots, int& actual_index);
    bool HasRotationKey(int index, const KeyHash& keyID);
    void AddEvalKey(KeySwitchingKey&& ksk);
    KeySwitchingKey& GetEvalKey(const KeyHash& keyID);
    double GetBootK();

    static RESCALE_TECHNIQUE translateRescalingTechnique(lbcrypto::ScalingTechnique technique);
    void PrepareNCCLCommunication();
    const std::vector<int> generateDigitGPUid(std::vector<std::vector<LimbRecord>>& meta, const int L, const int dnum);

    bool hasAuxilarPoly() const;
    RNSPoly getAuxilarPoly();
    void returnAuxilarPoly(RNSPoly&& c);
    void trimAuxilarPoly(size_t size);
    void clearAuxilarPoly();
    void clearAutomorphismKeys(const KeyHash& KeyID = {});
    void clearEvalMultKeys(const KeyHash& KeyID = {});
    void clearBootPrecomputation(int slots = -1);
    void clearParamSwitchKeys(const KeyHash& KeyID = {});

    friend Context GenCryptoContextGPU(const Parameters& param, const std::vector<int>& devs);
    friend void DeregisterCryptoContextGPU(const Parameters& param);
    friend void DeregisterCryptoContextGPU(Context cc);
    friend Context GetCurrentContext();
    friend void SetCurrentContext(Context&);
};

Context GenCryptoContextGPU(const Parameters& param, const std::vector<int>& devs);
void DeregisterCryptoContextGPU(const Parameters& param);
void DeregisterCryptoContextGPU(Context cc);
void DeregisterAllContexts();
Context GetCurrentContext();
void SetCurrentContext(Context& cc);
void AddSecretSwitchingKey(KeySwitchingKey&& ksk_a, KeySwitchingKey&& ksk_b);

bool HasSecretSwitchingKey(const Context& a, const Context& b, const KeyHash& key_b);
KeySwitchingKey& GetSecretSwitchingKey(const Context& a, const Context& b, const KeyHash& key_b);

int32_t normalyzeIndex(int32_t index, int32_t slots, int32_t N);
}
#endif
