#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::nano {

// Mistral 5 Nano Preview, text backbone only. This is not the Flash geometry.
constexpr int D = 3072, Vocab = 262144, Heads = 24, K = 128, V = 64, Steps = 3;
constexpr int QDim = Heads*K, KDim = Steps*QDim, VDim = Heads*Steps*V;
constexpr int ConvDim = QDim+KDim+VDim, GDPOut = Heads*V;
constexpr int MQHeads = 16, MQDim = 256, IndexDim = 128, IndexHeads = 4, SparseK = 2048;
constexpr int Latent = 768, FF = 4096, Experts = 512, Top = 10, Layers = 40;
constexpr int Groups = Latent*FF/32, MatrixBytes = Groups*17;
constexpr size_t ExpertBytes = 2*MatrixBytes;
constexpr int Boundary = D*3;
constexpr int MaxChunk = 8;
constexpr char Pattern[] = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
static_assert(sizeof(Pattern) == 73);
using BF = uint16_t;
using Byte = uint8_t;
using Stream = cudaStream_t;

inline void check(cudaError_t e, const char* call) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(call)+": "+cudaGetErrorString(e));
}
#define NANO_CU(expr) ::strata::nano::check((expr), #expr)

inline void require(bool ok, const std::string& reason) {
    if (!ok) throw std::runtime_error(reason);
}

struct Wide {
    float read[3], write[3], retain[3];
    const BF* norm = nullptr;
};

struct Slice {
    int slot[Top];
    float weight[Top];
    int n;
};

struct Routing {
    float logits[Experts];
    float input[Latent];
};

struct Hot {
    // Each expert has two unmodified packed matrices. Codes precede scales.
    const Byte* base;
    Slice selected;
};
struct HotBatch {
    Hot jobs[MaxChunk];
};

struct QuantWork {
    alignas(16) signed char q[Top*FF];
    uint16_t scales[Top*FF/32];
    float hidden[Top*FF], result[Top*Latent];
};

struct AttentionWork {
    float *scores, *sorted_scores, *probs;
    int *indices, *selected;
    void* temp;
    size_t temp_bytes;
    int* offsets=nullptr;
    int sort_items=0;
};

struct GDP {
    const BF *cq, *ck, *cv, *a_log, *dt, *norm;
    float *history, *state;
};

struct Scratch {
    float residual[Boundary], normalized[D], shortcut[D], update[D], shared[D];
    float qkv[ConvDim+GDPOut], decay[Heads], beta[Heads*Steps], mixer[MQHeads*MQDim];
    float ff[12288], latent[Latent], cold[Latent];
    float index_input[D], index_key[IndexDim], index_query[IndexHeads*IndexDim], index_weights[IndexHeads];
    Routing route;
    QuantWork work;
};

namespace gpu {
void greedy(const float* logits, int* work, Stream s);
void embed(const BF* embedding, int id, float* residual, Stream s);
void read(Wide w, const float* residual, float* x, Stream s,int n=1);
void write(Wide w, float* residual, const float* a, const float* b, Stream s,int n=1);
void gemv(const BF* w, int rows, int cols, const float* x, float* y, Stream s, int batch=1);
void activate(float* x, int size, Stream s,int n=1);
void gdp(GDP g, Scratch* t, Stream s,int n=1);
void layer_norm(float* dst, const float* src, const BF* weight, const BF* bias, int n, Stream s,int batch=1);
size_t sort_bytes(int n);
size_t segmented_bytes(int count,int batch);
void attention(Scratch* t, AttentionWork work, uint16_t* cache, int pos, Stream s,int batch=1);
bool tensor_decode();
void experts(Hot plan, Scratch* t, Stream s,bool tensor=tensor_decode());
void experts_batch(HotBatch plan,Scratch* t,Stream s);
void combine_batch(HotBatch plan,Scratch* t,const BF* norm,Stream s);
void copy_batch(float* dst,const float* src,int width,int count,Stream stream);
void combine(Hot plan, Scratch* t, const BF* norm, Stream s);
} // namespace gpu
} // namespace strata::nano
