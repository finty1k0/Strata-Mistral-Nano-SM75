#include "parallel.hpp"
#include <algorithm>
#include <cstddef>

namespace strata::nano {
namespace {
constexpr size_t Stride=sizeof(Scratch)/sizeof(float);
static_assert(Stride>=Vocab/4);
}
Parallel::Worker::Worker(int ordinal):arena(ordinal) {
    NANO_CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    NANO_CU(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));
    in=arena.reserve<float>(MaxChunk*Stride);
    out=arena.reserve<float>(MaxChunk*Stride);
}
Parallel::Worker::~Worker() {
    cudaSetDevice(arena.device);
    cudaStreamSynchronize(stream);
    cudaEventDestroy(done);
    cudaStreamDestroy(stream);
}
Parallel::Parallel(DeviceArena& owner):home(owner) {
    NANO_CU(cudaSetDevice(home.device));
    NANO_CU(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    for(int i=0;i<3;++i) helper[i]=std::make_unique<Worker>((home.device+i+1)%4);
    NANO_CU(cudaSetDevice(home.device));
}
Parallel::~Parallel() {
    cudaSetDevice(home.device);
    cudaEventDestroy(ready);
}
size_t Parallel::remote_bytes() const {
    size_t n=0;
    for(const auto& h:helper) n+=h->arena.used;
    return n;
}

void Parallel::enable_experts() {
    auto& a=helper[1]->arena;
    NANO_CU(cudaSetDevice(a.device));
    expert_work=a.reserve<Scratch>(MaxChunk);
    NANO_CU(cudaSetDevice(home.device));
}

void Parallel::enable_wide() {
    NANO_CU(cudaSetDevice(expert_device()));
    grouped=std::make_unique<Grouped>(helper[1]->arena);
    NANO_CU(cudaSetDevice(home.device));
    gemm=std::make_unique<TensorBlock>(home,3*4608,12288);
}

void Parallel::run_grouped(Plan plan,Scratch* owner,int n,Stream stream) {
    if(!plan.jobs) return;
    auto& h=*helper[1];
    NANO_CU(cudaSetDevice(h.arena.device));
    grouped->run(owner,plan,n,h.stream);
    NANO_CU(cudaEventRecord(h.done,h.stream));
    NANO_CU(cudaSetDevice(home.device));
    NANO_CU(cudaStreamWaitEvent(stream,h.done,0));
}

void Parallel::experts(const Hot& plan,Scratch* owner,Stream stream) {
    if(!plan.selected.n) return;
    // Stage::forward already synchronized the routing event. Input and output
    // on the owner are now safe to access. Use the opposite GPU while the
    // owner finishes the mixer and shared FFN, reusing the worker's stream.
    auto& h=*helper[1];
    const int dev=h.arena.device;
    NANO_CU(cudaSetDevice(dev));
    NANO_CU(cudaMemcpyPeerAsync(expert_work->route.input,dev,owner->route.input,home.device,
                               Latent*sizeof(float),h.stream));
    gpu::experts(plan,expert_work,h.stream);
    NANO_CU(cudaMemcpyPeerAsync(owner->work.result,home.device,expert_work->work.result,dev,
                               plan.selected.n*Latent*sizeof(float),h.stream));
    NANO_CU(cudaEventRecord(h.done,h.stream));
    NANO_CU(cudaSetDevice(home.device));
    NANO_CU(cudaStreamWaitEvent(stream,h.done,0));
}

void Parallel::experts_batch(const HotBatch& batch,Scratch* owner,Stream stream) {
    auto& h=*helper[1];
    NANO_CU(cudaSetDevice(h.arena.device));
    gpu::copy_batch(expert_work->route.input,owner->route.input,Latent,MaxChunk,h.stream);
    gpu::experts_batch(batch,expert_work,h.stream);
    gpu::copy_batch(owner->work.result,expert_work->work.result,Top*Latent,MaxChunk,h.stream);
    NANO_CU(cudaEventRecord(h.done,h.stream));
    NANO_CU(cudaSetDevice(home.device));
    NANO_CU(cudaStreamWaitEvent(stream,h.done,0));
}

Rows Parallel::load(Checkpoint& cp,const std::vector<std::pair<std::string,int>>& seq,int cols) {
    Rows p{};
    p.cols=cols;
    for(auto& [name,len]:seq) p.rows+=len;
    require(p.rows%16==0 && cols%128==0 && p.rows<=Vocab,"invalid dense parallel shape");
    const int rows=p.rows/4;
    for(int i=0;i<4;++i) {
        DeviceArena& dst=i ? helper[i-1]->arena : home;
        NANO_CU(cudaSetDevice(dst.device));
        BF* ptr=p.w[i]=dst.reserve<BF>(size_t(rows)*cols);
        int start=0;
        for(auto& [name,len]:seq) {
            int lo=std::max(start,i*rows), hi=std::min(start+len,(i+1)*rows);
            if(hi>lo) {
                cp.read_rows(name,len,cols,lo-start,hi-lo,ptr);
                ptr+=size_t(hi-lo)*cols;
            }
            start+=len;
        }
    }
    NANO_CU(cudaSetDevice(home.device));
    // Decode shards remain unchanged. Cache the other three shards locally
    // once to keep all four prefill stages independent. The head runs once.
    if(gemm && p.rows!=Vocab) {
        size_t elems=size_t(rows)*cols;
        auto* local=home.reserve<BF>(3*elems);
        for(int i=1;i<4;++i)
            NANO_CU(cudaMemcpyPeer(local+(i-1)*elems,home.device,p.w[i],helper[i-1]->arena.device,elems*sizeof(BF)));
        TensorBlock::pack(local,3*elems);
        p.replica=local;
    }
    return p;
}

void Parallel::run(const Rows& p,const float* x,float* y,int batch,Stream stream) {
    const int rows=p.rows/4;
    if(batch>MaxChunk) {
        require(gemm && p.replica,"missing local prefill projection");
        gemm->run(p.w[0],rows,p.cols,x,y,batch,stream);
        gemm->run(p.replica,3*rows,p.cols,x,y+rows,batch,stream,true);
        return;
    }
    // Each worker owns a separate stream and scratch, even if the next pipeline
    // stage is on that device. Re-record only after all waits have been queued.
    NANO_CU(cudaEventRecord(ready,stream));
    gpu::gemv(p.w[0],rows,p.cols,x,y,stream,batch);
    for(int i=1;i<4;++i) {
        auto& h=*helper[i-1];
        const int dev=h.arena.device;
        NANO_CU(cudaSetDevice(dev));
        NANO_CU(cudaStreamWaitEvent(h.stream,ready,0));
        if(batch>1) gpu::copy_batch(h.in,x,p.cols,batch,h.stream);
        else
            NANO_CU(cudaMemcpyPeerAsync(h.in,dev,x,home.device,
                                        p.cols*sizeof(float),h.stream));
        gpu::gemv(p.w[i],rows,p.cols,h.in,h.out,h.stream,batch);
        if(batch>1) gpu::copy_batch(y+i*rows,h.out,rows,batch,h.stream);
        else
            NANO_CU(cudaMemcpyPeerAsync(y+i*rows,home.device,h.out,dev,
                                        rows*sizeof(float),h.stream));
        NANO_CU(cudaEventRecord(h.done,h.stream));
    }
    NANO_CU(cudaSetDevice(home.device));
    for(auto& h:helper) NANO_CU(cudaStreamWaitEvent(stream,h->done,0));
}
} // namespace strata::nano
