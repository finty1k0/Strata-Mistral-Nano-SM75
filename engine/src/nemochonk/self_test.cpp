#include "model.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>

namespace strata::nano {
namespace {
using Floats=std::vector<float>;
using BFs=std::vector<BF>;
using Bytes=std::vector<Byte>;
BF trunc_bf(float x) { return BF(std::bit_cast<uint32_t>(x)>>16); }
float expand(BF x) { return std::bit_cast<float>(uint32_t(x)<<16); }
float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
template<class T> void put(T* dst,const T* src,size_t n) {
    NANO_CU(cudaMemcpy(dst,src,n*sizeof(T),cudaMemcpyHostToDevice));
    NANO_CU(cudaStreamSynchronize(nullptr)); // tests consume data on a nonblocking stream
}
template<class T> T* upload(DeviceArena& arena,const std::vector<T>& values) {
    T* dst=arena.reserve<T>(values.size());
    put(dst,values.data(),values.size());
    return dst;
}
void compare(const char* label,const float* result,const Floats& expected,double tol) {
    Floats got(expected.size());
    NANO_CU(cudaMemcpy(got.data(),result,got.size()*sizeof(float),cudaMemcpyDeviceToHost));
    double max_abs=0,ss=0,norm=0;
    for(size_t i=0;i<got.size();++i) {
        require(std::isfinite(got[i]) && std::isfinite(expected[i]),std::string(label)+" NaN");
        double error=double(got[i])-expected[i];
        max_abs=std::max(max_abs,std::abs(error));
        ss+=error*error;
        norm+=double(expected[i])*expected[i];
    }
    double rel=std::sqrt(ss/std::max(1.e-20,norm));
    std::printf("%s rel_l2=%.7g max_abs=%.7g\n",label,rel,max_abs);
    require(rel<tol || max_abs<1.e-6,std::string(label)+" mismatch");
}

void check_dense(Stage& a,std::mt19937& rng) {
    auto* t=a.t;
    BFs mat(512*D);
    Floats x(D),out(512),residual(Boundary);
    for(auto& b:mat) b=trunc_bf((int(rng()%2001)-1000)/8192.f);
    for(auto& v:residual) v=(int(rng()%2001)-1000)/1024.f;
    Wide w{{.3f,.5f,.8f},{1.f,.6f,1.4f},{.92f,.99f,.94f},upload(a.arena,BFs(D,trunc_bf(1.f)))};
    put(t->residual,residual.data(),Boundary);
    gpu::read(w,t->residual,t->normalized,a.stream);
    for(int j=0;j<D;++j) for(int i=0;i<3;++i) x[j]+=residual[i*D+j]*w.read[i];
    double ss=std::inner_product(x.begin(),x.end(),x.begin(),0.);
    for(auto& v:x) v/=std::sqrt(ss/D+1e-5);
    auto* weights=upload(a.arena,mat);
    gpu::gemv(weights,512,D,t->normalized,t->ff,a.stream);
    gpu::write(w,t->residual,t->normalized,nullptr,a.stream);
    NANO_CU(cudaStreamSynchronize(a.stream));
    for(int i=0;i<512;++i) {
        double dot=0;
        for(int j=0;j<D;++j) dot+=x[j]*expand(mat[i*D+j]);
        out[i]=float(dot);
    }
    for(int i=0;i<Boundary;++i) residual[i]=residual[i]*w.retain[i/D]+x[i%D]*w.write[i/D];
    compare("wide+BF16 gemv",t->ff,out,2.e-5);
    compare("wide write",t->residual,residual,2.e-6);
    for(int j=0;j<MaxChunk;++j) {
        Floats input=x;
        for(auto& v:input) v*=float(j+1);
        put(t[j].normalized,input.data(),D);
    }
    for(int n:{2,4,8}) {
        gpu::gemv(weights,512,D,t->normalized,t->ff,a.stream,n);
        NANO_CU(cudaStreamSynchronize(a.stream));
        for(int j=0;j<n;++j) {
            Floats ref=out;
            for(auto& z:ref) z*=float(j+1);
            compare("prefill BF16 gemv",t[j].ff,ref,2.e-5);
        }
    }
}

void check_image_grid(Stage& stage) {
    auto wide=parse_pixels(28,56,std::string(28*56*8,'A'));
    auto tall=parse_pixels(56,28,std::string(56*28*8,'A'));
    validate_placeholders({1,3,10,10,13,21424,10,12,10,13,4},{wide,tall});
    auto rejects=[](auto f) {
        try {f();} catch(const std::runtime_error&) {return;}
        throw std::runtime_error("invalid image accepted");
    };
    rejects([&](){ validate_placeholders({10,12,10,13},{wide}); });
    rejects([&](){ validate_placeholders({10,10,13},{tall}); });
    rejects([&](){ validate_placeholders({10,10,13},{}); });
    rejects([&](){ validate_placeholders({1,2},{tall}); });
    rejects([&](){ parse_pixels(28,28,"AAA"); });
    rejects([&](){ parse_pixels(28,28,std::string(28*28*8,'/')); });
    rejects([&](){ parse_pixels(28,28,std::string(28*28*8,'!')); });
    Floats feature(D),expected(Boundary);
    for(int i=0;i<D;++i) feature[i]=float(i%29)-15.f;
    for(int i=0;i<Boundary;++i) expected[i]=feature[i%D];
    auto* f=upload(stage.arena,feature);
    load_visual_token(f,stage.t->residual,stage.stream);
    NANO_CU(cudaStreamSynchronize(stage.stream));
    compare("image -> three residuals",stage.t->residual,expected,1.e-8);
}

void check_gdp(Stage& a,std::mt19937& rng) {
    auto* t=a.t;
    GDP g{};
    BFs weights(ConvDim*4);
    for(auto& w:weights) w=trunc_bf((int(rng()%2001)-1000)/1024.f);
    g.cq=upload(a.arena,weights); g.ck=g.cq+4*QDim; g.cv=g.ck+4*KDim;
    g.a_log=upload(a.arena,BFs(Heads,trunc_bf(-1.f)));
    g.dt=upload(a.arena,BFs(Heads,trunc_bf(.25f)));
    g.norm=upload(a.arena,BFs(GDPOut,trunc_bf(1.5f)));
    Floats history(ConvDim*3),state(Heads*V*K);
    g.history=upload(a.arena,history);
    g.state=upload(a.arena,state);
    for(int iter=0;iter<6;++iter) {
        Floats qkv(ConvDim),gate(GDPOut),beta(Heads*Steps),decay(Heads),expected(GDPOut);
        for(auto* row:{&qkv,&gate,&beta,&decay})
            for(auto& z:*row) z=(int(rng()%2001)-1000)/512.f;
        put(t->qkv,qkv.data(),ConvDim); put(t->qkv+ConvDim,gate.data(),GDPOut);
        put(t->beta,beta.data(),beta.size()); put(t->decay,decay.data(),Heads);
        gpu::gdp(g,t,a.stream);
        for(int i=0;i<ConvDim;++i) {
            float v=qkv[i]*expand(weights[4*i+3]);
            for(int j=0;j<3;++j) v+=history[j*ConvDim+i]*expand(weights[4*i+j]);
            history[i]=history[ConvDim+i];
            history[ConvDim+i]=history[2*ConvDim+i];
            history[2*ConvDim+i]=qkv[i];
            qkv[i]=v*sigmoid(v);
        }
        for(int j=0;j<QDim+KDim;j+=K) {
            auto* p=&qkv[j];
            double ss=std::inner_product(p,p+K,p,0.);
            for(int i=0;i<K;++i) p[i]/=std::sqrt((ss+1.e-6)*(j<QDim?K:1));
        }
        for(int h=0;h<Heads;++h) {
            float d=std::exp(-std::exp(-1.f)*std::log1p(std::exp(decay[h]+.25f)));
            float ss=0;
            for(int i=0;i<V;++i) {
                int r=h*V+i;
                auto* z=&state[r*K];
                for(int j=0;j<K;++j) z[j]*=d;
                for(int step=0;step<Steps;++step) {
                    int b=h*Steps+step;
                    auto* key=&qkv[QDim+b*K];
                    double pred=std::inner_product(z,z+K,key,0.);
                    float delta=sigmoid(beta[b])*(qkv[QDim+KDim+b*V+i]-pred);
                    for(int j=0;j<K;++j) z[j]+=delta*key[j];
                }
                float y=std::inner_product(z,z+K,&qkv[h*K],0.);
                expected[r]=y*gate[r]*sigmoid(gate[r]);
                ss+=expected[r]*expected[r];
            }
            for(int i=0;i<V;++i) expected[h*V+i]*=1.5f/std::sqrt(ss/V+1.e-5f);
        }
        NANO_CU(cudaStreamSynchronize(a.stream));
        compare("GDP",t->mixer,expected,2.e-5);
    }
    compare("GDP state",g.state,state,3.e-6);
}

void check_sparse(Stage& a) {
    auto* t=a.t;
    constexpr int W=2*MQDim+IndexDim;
    // The first key would dominate the dense value sum. At 2049 positions
    // the indexer must drop it and retain the new token in the causal set.
    BFs rows(W*(SparseK+1));
    for(int i=0;i<SparseK;++i) {
        rows[i*W+2*MQDim]=trunc_bf(i==0 ? -1.f : 1.f);
        for(int j=0;j<MQDim;++j) rows[i*W+MQDim+j]=trunc_bf(i==0 ? 8192.f : 1.f);
    }
    auto* cache=upload(a.arena,rows);
    Floats qkv(MQHeads*MQDim+2*MQDim), key(IndexDim),query(IndexHeads*IndexDim),w(IndexHeads);
    key[0]=2.f; query[0]=w[0]=1.f;
    std::fill(qkv.end()-MQDim,qkv.end(),3.f);
    put(t->qkv,qkv.data(),qkv.size()); put(t->index_key,key.data(),IndexDim);
    put(t->index_query,query.data(),query.size()); put(t->index_weights,w.data(),IndexHeads);
    gpu::attention(t,a.work,cache,SparseK-1,a.stream);
    NANO_CU(cudaStreamSynchronize(a.stream));
    compare("MQA dense boundary",t->mixer,Floats(MQDim*MQHeads,1.f+8193.f/SparseK),1.e-6);
    gpu::attention(t,a.work,cache,SparseK,a.stream);
    NANO_CU(cudaStreamSynchronize(a.stream));
    compare("DSA sparse boundary",t->mixer,Floats(MQDim*MQHeads,1.f+4.f/SparseK),1.e-6);
}

void check_experts(Stage& a,std::mt19937& rng) {
    auto* t=a.t;
    int slots[Experts];
    float logits[Experts]{},bias[Experts]{};
    for(int j=0;j<Experts;++j) slots[j]=j<5 ? j : -(j-5)-1;
    bias[511]=1.f;
    Popularity counts{};
    auto split=route(logits,bias,slots,counts,nullptr);
    require(split.cpu.n==5 && split.gpu.selected.n==5 && counts[511] && !counts[9] &&
            std::abs(split.cpu.weight[0]-.316f)<1.e-6f,"routing rank/weight mismatch");
    Bytes weights(ExpertBytes),packed(MatrixBytes);
    for(int j=0;j<2;++j) {
        for(int i=0;i<Groups*16;++i) weights[j*MatrixBytes+i]=Byte(rng());
        for(int i=0;i<Groups;++i) weights[j*MatrixBytes+Groups*16+i]=Byte(115+rng()%7);
    }
    auto* dot=quant::dot_kernel(quant::Type::MXFP4,quant::Arith::Avx2,quant::Isa::Avx2);
    auto* act=quant::act_kernel(quant::Type::Q8_0,quant::Arith::Avx2,quant::Isa::Avx2);
    require(dot && act && quant::caps().avx2,"AVX2 unavailable");
    Floats x(Latent),h(FF),y(Latent),cold(Latent);
    for(auto& v:x) v=(int(rng()%2000)-1000)/512.f;
    std::fill_n(x.data(),32,1.e-38f);
    for(auto& v:cold) v=(int(rng()%1000)-500)/512.f;
    Bytes q(FF/32*34);
    for(int j=0;j<2;++j) {
        int k=j?FF:Latent;
        require(check_cold_kernel(weights.data()+j*MatrixBytes,j?h.data():x.data(),k),
                "cold AVX2 mismatch");
        auto& out=j?y:h;
        act->fn(j?h.data():x.data(),q.data(),k);
        repack_matrix(weights.data()+j*MatrixBytes,packed.data());
        for(size_t i=0;i<out.size();++i) {
            dot->fn(k,&out[i],packed.data()+i*(k/32)*17,q.data());
            if(!j) {
                float z=16.f*std::tanh(std::max(0.f,out[i])/16.f);
                out[i]=z*z;
            }
        }
    }
    Hot plan{upload(a.arena,weights),{}};
    plan.selected.n=1; plan.selected.weight[0]=.7f;
    put(t->route.input,x.data(),Latent); put(t->cold,cold.data(),Latent);
    auto* norm=upload(a.arena,BFs(Latent,trunc_bf(1.f)));
    gpu::experts(plan,t,a.stream); gpu::combine(plan,t,norm,a.stream);
    NANO_CU(cudaStreamSynchronize(a.stream));
    compare("DP4A vs AVX2",t->work.result,y,.001);
    for(int i=0;i<Latent;++i) y[i]=.7f*y[i]+cold[i];
    double ss=std::inner_product(y.begin(),y.end(),y.begin(),0.);
    for(auto& v:y) v/=std::sqrt(ss/Latent+1.e-5);
    compare("latent merge",t->latent,y,.001);
}
} // namespace

int self_test() {
    int n=0;
    if(cudaGetDeviceCount(&n)!=cudaSuccess || !n) return 77;
    std::mt19937 rng(952);
    Stage stage(0,8192);
    {
        Floats scores(Vocab,-100.f);
        int* work=stage.arena.reserve<int>(256);
        float* data=stage.arena.reserve<float>(Vocab);
        auto check_id=[&](int expected) {
            put(data,scores.data(),Vocab);
            gpu::greedy(data,work,stage.stream);
            NANO_CU(cudaStreamSynchronize(stage.stream));
            int id=-1;
            NANO_CU(cudaMemcpy(&id,work,sizeof(id),cudaMemcpyDeviceToHost));
            require(id==expected,"greedy selection expected "+std::to_string(expected)+" got "+std::to_string(id));
        };
        check_id(0);
        scores.back()=-1; check_id(Vocab-1);
        scores[708]=scores[78880]=-1; check_id(708);
        scores[3000]=NAN; check_id(-1);
    }
    check_image_grid(stage);
    check_dense(stage,rng);
    check_gdp(stage,rng);
    check_sparse(stage);
    check_experts(stage,rng);
    std::puts("PASS");
    return 0;
}
} // namespace strata::nano
