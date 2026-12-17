#include "experts.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <omp.h>

namespace strata::nano {
void repack_matrix(const Byte* src, Byte* dst) {
    for(int i=0;i<Groups;++i) {
        const auto* in=src+16*i;
        auto* p=dst+17*i;
        p[0]=src[Groups*16+i];
        for(int j=0;j<8;++j) {
            unsigned lo=in[j],hi=in[j+8];
            p[1+2*j]=(lo&15u)|(hi<<4);
            p[2+2*j]=(lo>>4)|(hi&240u);
        }
    }
}

void ExpertBank::load(Checkpoint& source, DeviceArena& arena, const std::string& prefix,
                      int slots, const Popularity& history) {
    require(slots>=0 && slots<=Experts,"bad number of resident experts");
    source.host_float(prefix+"router_biases",bias.data(),Experts);
    std::array<int,Experts> order;
    std::iota(order.begin(),order.end(),0);
    std::stable_sort(order.begin(),order.end(),[&](int i,int j) {return history[i]>history[j];});
    for(int i=0;i<Experts;++i) placement[order[i]]=i<slots ? i : -(i-slots)-1;

    // Keep exactly one resident copy of every expert, with no full host mirror.
    device=arena.reserve<Byte>(slots*ExpertBytes);
    host.reset(new Byte[(Experts-slots)*ExpertBytes]);
    std::vector<Byte> raw(ExpertBytes);
    for(int i=0;i<Experts;++i) {
        source.expert(prefix,i,raw.data());
        int pos=placement[i];
        if(pos>=0) {
            NANO_CU(cudaMemcpy(device+size_t(pos)*ExpertBytes,raw.data(),ExpertBytes,cudaMemcpyHostToDevice));
        } else {
            Byte* p=host.get()+size_t(-pos-1)*ExpertBytes;
            repack_matrix(raw.data(),p);
            repack_matrix(raw.data()+MatrixBytes,p+MatrixBytes);
        }
    }
}

Dispatch route(const float* logits, const float* bias, const int* slots,
               Popularity& counts, const Byte* base) {
    // Bias corrects the ranking only. Routing weights use the unbiased sigmoid.
    float score[Experts], key[Experts];
    int order[Experts];
    for(int j=0;j<Experts;++j) {
        score[j]=1.f/(1.f+std::exp(-logits[j]));
        key[j]=score[j]+bias[j];
        if(!std::isfinite(key[j])) throw std::runtime_error("nonfinite router score");
        order[j]=j;
    }
    std::partial_sort(order,order+Top,order+Experts,[&](int i,int j) {
        return key[i]>key[j] || (key[i]==key[j] && i<j);
    });
    float sum=0;
    for(int j=0;j<Top;++j) sum+=score[order[j]];
    if (!(sum>0.f)) throw std::runtime_error("zero routing denominator");
    Dispatch d{};
    d.gpu.base=base;
    for(int j=0;j<Top;++j) {
        int id=order[j], slot=slots[id];
        ++counts[id];
        auto& slice=slot>=0 ? d.gpu.selected : d.cpu;
        slice.slot[slice.n]=slot>=0 ? slot : -slot-1;
        slice.weight[slice.n]=score[id]/sum*3.16f;
        ++slice.n;
    }
    return d;
}

Dispatch ExpertBank::select(const float* logits) {
    auto d=route(logits,bias.data(),placement.data(),counts,device);
    hits+=d.gpu.selected.n;
    return d;
}

HostPool::HostPool(int nthreads) : threads(nthreads) {
    using namespace quant;
    auto* dk=dot_kernel(Type::MXFP4,Arith::Avx2,Isa::Avx2);
    auto* ak=act_kernel(Type::Q8_0,Arith::Avx2,Isa::Avx2);
    require(caps().avx2 && dk && ak,"Nano requires AVX2, FMA and F16C");
    require(threads>=1 && threads<=omp_get_num_procs(),"invalid CPU thread count");
    dot=dk->fn; quantize=ak->fn;
    std::fprintf(stderr,"[nano] CPU %s x %s, %d threads\n",dk->name,ak->name,threads);
}

void HostPool::run(const ExpertBank& layer, const Slice& cpu, const float* x, float* partial) {
    if(!cpu.n) { std::fill_n(partial,Latent,0.f); return; }
    quantize(x,qx,Latent);
    const Byte* w1[Top];
    const Byte* w2[Top];
    for(int i=0;i<cpu.n;++i) {
        w1[i]=layer.host_matrix(cpu.slot[i],0);
        w2[i]=layer.host_matrix(cpu.slot[i],1);
    }
    // Split on 32-row boundaries so a worker can quantize W1's output immediately.
    // This region runs while the device executes the mixer and its own expert list.
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for(int group=0;group<cpu.n*(FF/32);++group) {
            int job=group/(FF/32), block=group%(FF/32);
            auto* y=hidden[job]+block*32;
            for(int k=0;k<32;++k) {
                float v;
                dot(Latent,&v,w1[job]+(block*32+k)*(Latent/32)*17,qx);
                float a=v>0 ? 16.f*std::tanh(v/16.f) : 0.f;
                y[k]=a*a;
            }
            quantize(y,qhidden[job]+block*34,32);
        }
        #pragma omp for schedule(static)
        for(int row=0;row<cpu.n*Latent;++row) {
            int j=row/Latent, r=row%Latent;
            dot(FF,&output[j][r],w2[j]+r*(FF/32)*17,qhidden[j]);
        }
        #pragma omp for schedule(static)
        for(int i=0;i<Latent;++i) {
            float y=0;
            for(int j=0;j<cpu.n;++j) y+=cpu.weight[j]*output[j][i];
            partial[i]=y;
        }
    }
}
} // namespace strata::nano
