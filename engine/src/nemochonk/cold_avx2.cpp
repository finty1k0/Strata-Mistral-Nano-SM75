#include "experts.hpp"
#include "cold_avx2.hpp"
#include "wide.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::nano {
void repack_cold(const Byte* src,Byte* dst) {
    // Same 17 bytes per K32 group, adjacent code blocks for 32-byte loads.
    for(int i=0;i<Groups;++i) {
        const Byte* p=src+i*16;
        for(int j=0;j<8;++j) {
            dst[i*16+2*j]=(p[j]&15u)|(p[j+8]<<4);
            dst[i*16+2*j+1]=(p[j]>>4)|(p[j+8]&240u);
        }
    }
    std::memcpy(dst+Groups*16,src+Groups*16,Groups);
}

template<int K>
static inline float row(const Byte* matrix,int r,const cold::Pair* x) {
    return cold::dot_row<K>(matrix+r*(K/2),matrix+Groups*16+r*(K/32),x);
}

// Compare every row with Strata's AVX2 arithmetic contract.
bool check_cold_kernel(const Byte* raw, const float* input, int k) {
    using namespace quant;
    auto dk=dot_kernel(Type::MXFP4,Arith::Avx2,Isa::Avx2);
    auto ak=act_kernel(Type::Q8_0,Arith::Avx2,Isa::Avx2);
    if(!dk || !ak || (k!=Latent && k!=FF)) return false;
    std::vector<Byte> ref(MatrixBytes),packed(MatrixBytes);
    repack_matrix(raw,ref.data());
    repack_cold(raw,packed.data());
    Byte q[FF/32*34];
    cold::Pair p[FF/64];
    ak->fn(input,q,k);
    cold::prepare(p,q,k);
    for(int r=0;r<FF*Latent/k;++r) {
        float a;
        dk->fn(k,&a,ref.data()+r*(k/32)*17,q);
        float b=k==Latent ? row<Latent>(packed.data(),r,p) : row<FF>(packed.data(),r,p);
        if(std::memcmp(&a,&b,sizeof(a))) return false;
    }
    return true;
}

void HostPool::run(const ExpertBank& layer,const Slice& cpu,const float* x,float* partial) {
    if(!cpu.n) { std::fill_n(partial,Latent,0.f); return; }
    cold::Pair in[Latent/64], mid[Top][FF/64];
    quantize(x,qx,Latent);
    cold::prepare(in,qx,Latent);
    const Byte* w1[Top];
    const Byte* w2[Top];
    for(int j=0;j<cpu.n;++j) {
        w1[j]=layer.host_matrix(cpu.slot[j],0);
        w2[j]=layer.host_matrix(cpu.slot[j],1);
    }
    #pragma omp parallel num_threads(threads)
    {
        // Two full groups per iteration. Quantize and prepare W2 activations
        // on the same worker so only one mid-layer barrier is required.
        #pragma omp for schedule(static)
        for(int g=0;g<cpu.n*(FF/64);++g) {
            int j=g/(FF/64), b=g%(FF/64);
            float y[64];
            Byte q[68];
            for(int i=0;i<64;++i) {
                float v=row<Latent>(w1[j],64*b+i,in);
                float t=v>0 ? 16.f*std::tanh(v/16.f) : 0.f;
                y[i]=t*t;
            }
            quantize(y,q,64);
            cold::prepare(&mid[j][b],q,64);
        }
        #pragma omp for schedule(static) nowait
        for(int r=0;r<cpu.n*Latent;++r) {
            int j=r/Latent,i=r%Latent;
            output[j][i]=row<FF>(w2[j],i,mid[j]);
        }
    }
    std::fill_n(partial,Latent,0.f);
    for(int j=0;j<cpu.n;++j)
        for(int i=0;i<Latent;++i) partial[i]+=cpu.weight[j]*output[j][i];
}
// During pipelined prefill each task owns one entire expert and its scratch.
// All stages share the same OpenMP team. Accumulate only after the join, in
// route order, so timing and task placement cannot affect rounding.
void HostPool::batch(const ExpertBank& layer,const Dispatch* jobs,const Routing* inputs,
                     float* partial,int n) const {
    // OpenMP workers can execute tasks from other stages. Capture the
    // producer's storage by pointer, never by the executing thread's TLS.
    struct Temp {
        alignas(64) float result[Large][Top][Latent];
        cold::Pair in[Large][Latent/64];
    };
    static thread_local std::unique_ptr<Temp> scratch(new Temp);
    auto* result=scratch->result;
    auto* in=scratch->in;
    #pragma omp taskgroup
    {
        for(int i=0;i<n;++i) {
            if(!jobs[i].cpu.n) continue;
            Byte tmp[Latent/32*34];
            quantize(inputs[i].input,tmp,Latent);
            cold::prepare(in[i],tmp,Latent);
            for(int j=0;j<jobs[i].cpu.n;++j) {
                int slot=jobs[i].cpu.slot[j];
                auto* w1=layer.host_matrix(slot,0);
                auto* w2=layer.host_matrix(slot,1);
                #pragma omp task firstprivate(i,j,w1,w2) shared(in,result)
                {
                    cold::Pair mid[FF/64];
                    for(int b=0;b<FF/64;++b) {
                        float y[64];
                        Byte q[68];
                        for(int k=0;k<64;++k) {
                            float v=row<Latent>(w1,64*b+k,in[i]);
                            float a=v>0 ? 16.f*std::tanh(v/16.f) : 0.f;
                            y[k]=a*a;
                        }
                        quantize(y,q,64);
                        cold::prepare(mid+b,q,64);
                    }
                    for(int k=0;k<Latent;++k) result[i][j][k]=row<FF>(w2,k,mid);
                }
            }
        }
    }
    std::fill_n(partial,n*Latent,0.f);
    for(int i=0;i<n;++i)
        for(int j=0;j<jobs[i].cpu.n;++j)
            for(int k=0;k<Latent;++k)
                partial[i*Latent+k]+=jobs[i].cpu.weight[j]*result[i][j][k];
}
} // namespace strata::nano
