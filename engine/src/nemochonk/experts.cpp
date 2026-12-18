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
    resident=slots;
    host.reset(new Byte[(Experts-slots)*ExpertBytes]);
    std::vector<Byte> raw(ExpertBytes);
    for(int i=0;i<Experts;++i) {
        source.expert(prefix,i,raw.data());
        int pos=placement[i];
        if(pos>=0) {
            NANO_CU(cudaMemcpy(device+size_t(pos)*ExpertBytes,raw.data(),ExpertBytes,cudaMemcpyHostToDevice));
        } else {
            Byte* p=host.get()+size_t(-pos-1)*ExpertBytes;
            repack_cold(raw.data(),p);
            repack_cold(raw.data()+MatrixBytes,p+MatrixBytes);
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

Dispatch ExpertBank::select_wide(const float* logits) {
    auto d=route(logits,bias.data(),extended.data(),counts,device);
    hits+=d.gpu.selected.n;
    return d;
}

void ExpertBank::extend(Byte* storage,int count,int offset) {
    first_slot=offset;
    overlay=storage+size_t(offset)*ExpertBytes;
    extra=std::min(Experts-resident,count);
    restore(first_slot+extra);
}

// Populate the temporary cache from the original CPU-resident copy. Restore
// adjacent K indices from the half-block layout without requantizing.
int ExpertBank::restore(int dirty_slots, int protected_slots) {
    // KV rows below the next prompt end belong exclusively to attention.
    // Leave those experts on the CPU, even when their bytes are still valid.
    const int skip=std::clamp(protected_slots-first_slot,0,extra);
    extended=placement;
    for(int& slot:extended)
        if(slot<0 && -slot>skip && -slot<=extra) slot=resident-slot-1;
    // Every MQA layer writes a contiguous prefix. Intersect its high-water
    // mark with this bank's range, including a partially overwritten slot.
    int touched=std::clamp(dirty_slots-first_slot,0,extra);
    if(touched<=skip) return 0;
    std::vector<Byte> buf(ExpertBytes);
    for(int slot=skip;slot<touched;++slot) {
        for(int m=0;m<2;++m) {
            const auto* src=host_matrix(slot,m);
            auto* dst=buf.data()+m*MatrixBytes;
            for(int i=0;i<Groups;++i) for(int j=0;j<8;++j) {
                unsigned a=src[i*16+j*2],b=src[i*16+j*2+1];
                dst[i*16+j]=(a&15)|(b<<4);
                dst[i*16+j+8]=(a>>4)|(b&240);
            }
            std::copy_n(src+Groups*16,Groups,dst+Groups*16);
        }
        NANO_CU(cudaMemcpy(overlay+slot*ExpertBytes,buf.data(),ExpertBytes,cudaMemcpyHostToDevice));
    }
    return touched-skip;
}

HostPool::HostPool(int nthreads) : threads(nthreads) {
    using namespace quant;
    auto* dk=dot_kernel(Type::MXFP4,Arith::Avx2,Isa::Avx2);
    auto* ak=act_kernel(Type::Q8_0,Arith::Avx2,Isa::Avx2);
    require(caps().avx2 && dk && ak,"Nano requires AVX2, FMA and F16C");
    require(threads>=1 && threads<=omp_get_num_procs(),"invalid CPU thread count");
    quantize=ak->fn;
    std::fprintf(stderr,"[nano] CPU %s x %s, %d threads\n",dk->name,ak->name,threads);
}

} // namespace strata::nano
