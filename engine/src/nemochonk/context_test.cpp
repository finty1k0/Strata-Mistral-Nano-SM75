// Exercise the last position of the real CUDA sparse attention kernel without
// doing a whole-model prefill. Sparse sentinel rows are spread over all pages.
#include "common.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

using namespace strata::nano;

namespace {
struct Buffers {
    std::vector<void*> ptrs;
    template<class T> T* get(size_t count) {
        T* p=nullptr;
        NANO_CU(cudaMalloc(&p,count*sizeof(T)));
        ptrs.push_back(p);
        return p;
    }
    ~Buffers() { for(auto* p:ptrs) cudaFree(p); }
};
BF bf(float x) { return BF(std::bit_cast<unsigned>(x)>>16); }
void check_length(int length) {
    constexpr int W=MQDim*2+IndexDim;
    int stride=length/SparseK;
    Buffers alloc;
    BF* cache=alloc.get<BF>(size_t(length)*W);
    NANO_CU(cudaMemset(cache,0,size_t(length)*W*sizeof(BF)));
    auto* device=alloc.get<Scratch>(1);
    AttentionWork w{};
    w.probs=alloc.get<float>(SparseK*MQHeads);
    w.scores=alloc.get<float>(length); w.sorted_scores=alloc.get<float>(length);
    w.indices=alloc.get<int>(length); w.selected=alloc.get<int>(length);
    w.temp_bytes=gpu::sort_bytes(length); w.temp=alloc.get<Byte>(w.temp_bytes);
    auto host=std::make_unique<Scratch>();
    auto q=[](int h){return float(2*(h-7));};
    auto k=[](int j){return j==SparseK-1 ? 2.f : float(j%9-4)*.25f;};
    auto v=[](int j,int i) {
        if(j==SparseK-1) return 1024.f;
        if(!j) return -512.f;
        return float((unsigned(i)+3u*unsigned(j))%7u)-3.f;
    };
    std::vector<BF> rows((SparseK-1)*W);
    std::vector<int> expected;
    for(int j=0;j<SparseK-1;++j) {
        BF* r=rows.data()+j*W;
        r[0]=bf(k(j)); r[2*MQDim]=bf(1.f);
        for(int i=0;i<MQDim;++i) r[MQDim+i]=bf(v(j,i));
        expected.push_back(j*stride);
    }
    expected.push_back(length-1);
    // All other positions score zero. The last must replace the missing row.
    NANO_CU(cudaMemcpy2D(cache,size_t(W)*stride*sizeof(BF),rows.data(),W*sizeof(BF),
                         W*sizeof(BF),SparseK-1,cudaMemcpyHostToDevice));
    host->index_query[0]=host->index_weights[0]=1.f;
    host->index_key[0]=2.f;
    for(int h=0;h<MQHeads;++h) host->qkv[h*MQDim]=q(h);
    host->qkv[MQHeads*MQDim]=k(SparseK-1);
    for(int i=0;i<MQDim;++i) host->qkv[(MQHeads+1)*MQDim+i]=v(SparseK-1,i);
    NANO_CU(cudaMemcpy(device,host.get(),sizeof(Scratch),cudaMemcpyHostToDevice));
    gpu::attention(device,w,cache,length-1,nullptr);
    NANO_CU(cudaGetLastError());
    std::vector<int> got(SparseK);
    NANO_CU(cudaMemcpy(got.data(),w.selected,SparseK*sizeof(int),cudaMemcpyDeviceToHost));
    require(got[0]==length-1,"newest key missing or misranked");
    std::sort(got.begin(),got.end());
    require(got==expected,"selected wrong sparse positions");
    NANO_CU(cudaMemcpy(host.get(),device,sizeof(Scratch),cudaMemcpyDeviceToHost));
    double worst=0;
    for(int h=0;h<MQHeads;++h) {
        double z=0;
        std::vector<double> acc(MQDim);
        for(int j=0;j<SparseK;++j) {
            double p=std::exp(q(h)*k(j)/16.);
            z+=p;
            for(int i=0;i<MQDim;++i) acc[i]+=p*v(j,i);
        }
        for(int i=0;i<MQDim;++i) {
            double error=std::abs(host->mixer[h*MQDim+i]-acc[i]/z);
            require(std::isfinite(error),"nonfinite output at end of cache");
            worst=std::max(worst,error);
        }
    }
    std::printf("length=%d selected=%d max_abs=%.8g\n",length,SparseK,worst);
    require(worst<5.e-5,"sparse MQA value mismatch");
}
} // namespace

int main(int argc, char** argv) {
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    try {
        check_length(4096);
        check_length(131072);
        if(argc==2 && std::string(argv[1])=="--full") check_length(1048576);
        std::puts("PASS");
    } catch(const std::exception& error) {
        std::fprintf(stderr,"%s\n",error.what());
        return 1;
    }
    return 0;
}
