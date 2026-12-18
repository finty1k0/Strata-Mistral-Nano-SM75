// Optional four-card benchmark against the serial reduction on the same weights.
#include "parallel.hpp"
#include "strata/mgpu/probe.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
using namespace strata::nano;

int main(int argc,char** argv) {
    const bool skip_head=argc==3 && std::string(argv[2])=="--skip-head";
    if(argc!=2 && !skip_head) return 1;
    strata::mgpu::ProbeOptions o;
    o.devices={0,1,2,3}; o.keep_peer_access=true; o.doorbell=false;
    auto devs=strata::mgpu::probe(o);
    if(devs.size()!=4) return 77;
    for(int i=0;i<4;++i) for(int j=0;j<4;++j)
        if(i!=j && (!devs.link(i,j).data_ok || !devs.link(i,j).gbps_p2p)) return 77;
    Checkpoint source(argv[1]);
    DeviceArena a(3);
    Parallel team(a);
    Stream stream;
    NANO_CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    size_t step=sizeof(Scratch)/4;
    float* x=a.reserve<float>(step*8);
    float* y=a.reserve<float>(step*8);
    std::vector<float> input(step*8),ref(step*8),got(step*8);
    for(size_t i=0;i<input.size();++i) input[i]=(int(i%373)-197)/176.f;
    NANO_CU(cudaMemcpy(x,input.data(),input.size()*4,cudaMemcpyHostToDevice));
    auto bench=[&](const char* label,const std::vector<std::pair<std::string,int>>& data,int cols) {
        Rows parts=team.load(source,data,cols);
        DeviceArena mem(3);
        BF* w=mem.reserve<BF>(size_t(parts.rows)*cols);
        int offset=0;
        for(auto& [k,len]:data) {
            source.read_rows(k,len,cols,0,len,w+size_t(offset)*cols);
            offset+=len;
        }
        for(int i=0;i<4;++i) {NANO_CU(cudaSetDevice(i));NANO_CU(cudaDeviceSynchronize());}
        for(int n:{1,8}) {
            if(n>1 && parts.rows==Vocab) continue;
            auto run=[&](bool split) {
                if(split) team.run(parts,x,y,n,stream);
                else gpu::gemv(w,parts.rows,cols,x,y,stream,n);
            };
            auto time=[&](bool split) {
                for(int j=0;j<8;++j) run(split);
                NANO_CU(cudaStreamSynchronize(stream));
                auto t0=std::chrono::steady_clock::now();
                int loops=parts.rows==Vocab ? 30 : 150;
                for(int j=0;j<loops;++j) run(split);
                NANO_CU(cudaStreamSynchronize(stream));
                auto elapsed=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t0).count()/loops;
                NANO_CU(cudaMemcpy((split?got:ref).data(),y,step*8*4,cudaMemcpyDeviceToHost));
                return elapsed;
            };
            double local=time(false), peer=time(true);
            for(int i=0;i<n;++i)
                require(std::memcmp(got.data()+step*i,ref.data()+step*i,4*parts.rows)==0,"split projection mismatch");
            std::printf("%s batch=%d local=%.2f us parallel=%.2f us gain=%.2fx exact\n",label,n,local,peer,local/peer);
        }
    };
    const std::string k="layers.0.attention.";
    bench("GDP",{{k+"wq.weight",3072},{k+"wk.weight",9216},{k+"wv.weight",4608},{k+"wo_gate.weight",1536}},D);
    bench("GDP-out",{{k+"wo.weight",D}},1536);
    bench("shared-1",{{"layers.5.shared_experts.w1.weight",4096}},D);
    bench("shared-2",{{"layers.5.shared_experts.w2.weight",D}},4096);
    bench("dense-1",{{"layers.1.ffn.ffn.w1.weight",12288}},D);
    bench("dense-2",{{"layers.1.ffn.ffn.w2.weight",D}},12288);
    if(!skip_head) bench("head",{{"output.weight",Vocab}},D);
    team.enable_experts();
    {
        Scratch* scratch=a.reserve<Scratch>(MaxChunk);
        auto* local=a.reserve<Byte>(Top*ExpertBytes);
        DeviceArena peer(team.expert_device());
        auto* remote=peer.reserve<Byte>(Top*ExpertBytes);
        std::vector<Byte> weights(Top*ExpertBytes);
        for(int i=0;i<Top;++i) source.expert("layers.5.",i,weights.data()+i*ExpertBytes);
        NANO_CU(cudaMemcpy(remote,weights.data(),weights.size(),cudaMemcpyHostToDevice));
        NANO_CU(cudaDeviceSynchronize());
        NANO_CU(cudaSetDevice(3));
        NANO_CU(cudaMemcpy(local,weights.data(),weights.size(),cudaMemcpyHostToDevice));
        NANO_CU(cudaMemcpy(scratch->route.input,input.data(),Latent*sizeof(float),cudaMemcpyHostToDevice));
        NANO_CU(cudaDeviceSynchronize());
        for(int n:{1,3,8,10}) {
            Slice sel{};
            sel.n=n;
            for(int i=0;i<n;++i) sel.slot[i]=Top-1-i;
            auto bytes=n*Latent*sizeof(float);
            gpu::experts({local,sel},scratch,stream);
            NANO_CU(cudaStreamSynchronize(stream));
            NANO_CU(cudaMemcpy(ref.data(),scratch->work.result,bytes,cudaMemcpyDeviceToHost));
            NANO_CU(cudaMemset(scratch->work.result,0,bytes));
            NANO_CU(cudaDeviceSynchronize());
            team.experts({remote,sel},scratch,stream);
            NANO_CU(cudaStreamSynchronize(stream));
            NANO_CU(cudaMemcpy(got.data(),scratch->work.result,bytes,cudaMemcpyDeviceToHost));
            require(!std::memcmp(got.data(),ref.data(),bytes),"remote experts mismatch");
            std::printf("resident experts=%d local/peer exact\n",n);
        }
        HotBatch batch{};
        constexpr int sizes[]={0,1,9,5,10,4,3,8};
        for(int m=0;m<MaxChunk;++m) {
            auto& p=batch.jobs[m];
            p.base=remote;
            p.selected.n=sizes[m];
            for(int j=0;j<p.selected.n;++j) p.selected.slot[j]=(j+m)%Top;
            NANO_CU(cudaMemcpy(scratch[m].route.input,input.data()+m*step,Latent*sizeof(float),cudaMemcpyHostToDevice));
        }
        NANO_CU(cudaDeviceSynchronize());
        for(int m=0;m<MaxChunk;++m) gpu::experts({local,batch.jobs[m].selected},scratch+m,stream);
        NANO_CU(cudaStreamSynchronize(stream));
        for(int m=0;m<MaxChunk;++m) {
            NANO_CU(cudaMemcpy(ref.data()+m*step,scratch[m].work.result,Top*Latent*sizeof(float),cudaMemcpyDeviceToHost));
            NANO_CU(cudaMemset(scratch[m].work.result,0,Top*Latent*sizeof(float)));
        }
        NANO_CU(cudaDeviceSynchronize());
        team.experts_batch(batch,scratch,stream);
        NANO_CU(cudaStreamSynchronize(stream));
        for(int m=0;m<MaxChunk;++m) {
            auto bytes=sizes[m]*Latent*sizeof(float);
            NANO_CU(cudaMemcpy(got.data(),scratch[m].work.result,bytes,cudaMemcpyDeviceToHost));
            require(!std::memcmp(got.data(),ref.data()+m*step,bytes),"batched expert mismatch");
        }
        puts("batch with 0..10 resident experts exact");
    }
    NANO_CU(cudaSetDevice(3));
    NANO_CU(cudaStreamDestroy(stream));
    puts("PASS");
}
