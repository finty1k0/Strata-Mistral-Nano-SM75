// Exercise the last position of the real CUDA sparse attention kernel without
// doing a whole-model prefill. Sparse sentinel rows are spread over all pages.
#include "common.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <memory>
#include <random>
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
// Compare batched keys/values with per-position execution, including a
// boundary crossing and the first fully sparse block. Nonzero future rows
// must never contribute to an earlier result.
void check_batch(int start,int n) {
    constexpr int W=MQDim*2+IndexDim;
    const int length=start+n;
    const int items=std::min(length,32768)*n;
    Buffers a;
    BF* cache=a.get<BF>(size_t(length)*W);
    auto* rows=a.get<Scratch>(n);
    AttentionWork w{};
    w.probs=a.get<float>(SparseK*MQHeads*n);
    w.scores=a.get<float>(items);
    w.sorted_scores=a.get<float>(items);
    w.indices=a.get<int>(items);
    w.selected=a.get<int>(items);
    w.offsets=a.get<int>(n+1);
    w.sort_items=items;
    w.temp_bytes=std::max(gpu::sort_bytes(length),gpu::segmented_bytes(items/n,n));
    w.temp=a.get<Byte>(w.temp_bytes);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(-1.f,1.f);
    std::vector<BF> values(length*W);
    for(auto& x:values) x=bf(uniform(rng));
    std::vector<Scratch> src(n);
    for(auto& t:src) {
        for(auto& z:t.qkv) z=uniform(rng);
        for(auto& z:t.index_query) z=uniform(rng);
        for(auto& z:t.index_weights) z=uniform(rng);
        for(auto& z:t.index_key) z=uniform(rng);
    }
    NANO_CU(cudaMemcpy(rows,src.data(),n*sizeof(Scratch),cudaMemcpyHostToDevice));
    constexpr size_t cols=MQHeads*MQDim;
    std::vector<float> ref(n*cols),out(n*cols);
    for(bool batched:{false,true}) {
        NANO_CU(cudaMemcpy(cache,values.data(),values.size()*sizeof(BF),cudaMemcpyHostToDevice));
        if(batched) gpu::attention(rows,w,cache,start,nullptr,n);
        else for(int j=0;j<n;++j) gpu::attention(rows+j,w,cache,start+j,nullptr);
        NANO_CU(cudaMemcpy2D(batched?out.data():ref.data(),cols*4,rows->mixer,
                              sizeof(Scratch),cols*4,n,cudaMemcpyDeviceToHost));
    }
    float worst=0;
    for(size_t i=0;i<ref.size();++i) {
        float delta=std::abs(out[i]-ref[i]);
        require(std::isfinite(delta),"nonfinite batched attention");
        worst=std::max(worst,delta);
    }
    printf("batched MQA start=%d rows=%d max_abs=%.8g\n",start,n,worst);
    require(worst<1e-6f,"batched causal MQA mismatch");
}
} // namespace

int main(int argc, char** argv) {
    int count=0;
    if(cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    try {
        check_batch(0,128);
        check_batch(2017,61);
        check_batch(2048,256);
        check_batch(6144,255);
        check_batch(32760,33);
        check_batch(66001,17);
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
