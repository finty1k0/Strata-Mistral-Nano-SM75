#include "model.hpp"

#include <algorithm>
#include <condition_variable>
#include <exception>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <omp.h>

namespace strata::nano {

// One pending handoff per edge. The host guards event recording order; the
// actual GPU-to-GPU transfer and consumption stay asynchronous in Transport.
int Model::prefill(const int* tokens,int count,const volatile std::sig_atomic_t& cancel) {
    if(!opt.pipeline || opt.devices!=4 || count<MaxChunk*8) return 0;
    const bool large=opt.wide && count>=512;
    const int stride=large ? (count<4096 ? 128 : Large) : MaxChunk;
    const int tail=(count-1)%stride;
    // Leave a single token for the output head whenever possible.
    const int chunks=(count-1)/stride+(large && tail>MaxChunk);
    const bool profile=large && std::getenv("NANO_PREFILL_TRACE");
    require(pos+count<=opt.context,"prefill exceeds context");
    if(large && (dirty_end>WarmLimit || pos+count>WarmLimit)) {
        auto overlap=[](int end) {
            const size_t bytes=size_t(std::max(0,end-WarmLimit))*(2*MQDim+IndexDim)*sizeof(BF);
            return int((bytes+ExpertBytes-1)/ExpertBytes);
        };
        const int slots=overlap(dirty_end), reserved=overlap(pos+count);
        int restored=0;
        for(auto& s:stages) {
            NANO_CU(cudaSetDevice(s->team->expert_device()));
            NANO_CU(cudaDeviceSynchronize());
            for(auto& l:s->layers) if(l.bank) restored+=l.bank->restore(slots,reserved);
            NANO_CU(cudaDeviceSynchronize());
        }
        std::fprintf(stderr,"[nano] KV high water=%d restored=%d expert slots\n",dirty_end,restored);
        dirty_end=0;
    }
    // Mark before submission so a cancellation or a failed stage is safe.
    mark_kv_write(pos+count);
    for(int i=0;i<count;++i) require(tokens[i]>=0 && tokens[i]<Vocab,"invalid token");
    const int workers=std::min(omp_get_num_procs(),opt.threads+4);
    if(workers<5) return 0;
    // Preallocate cuts before the parallel region. Each worker fills only
    // its own vector after the last update for this position.
    std::vector<State*> cuts(chunks,nullptr);
    if(caching) {
        int interval=count<4096 ? 512 : 4096;
        while(interval<count/12) interval*=2;
        for(int j=0;j<chunks;++j) {
            int end=(j+1)*stride;
            if(end%interval==0 && end<count-1)
                cuts[j]=&snapshots[pos+end];
        }
    }
    std::mutex mutex;
    std::condition_variable changed;
    int pending[3]={}, made=0;
    bool done[3]={};
    std::exception_ptr error;
    // Threads 0..3 enqueue one ordered GPU stage each. The others execute
    // independent cold-expert tasks at the OpenMP team's implicit barrier.
    #pragma omp parallel num_threads(workers) proc_bind(close)
    {
        int d=omp_get_thread_num();
        if(d<4 && omp_get_num_threads()>=5) {
            try {
                auto& stage=*stages[d];
                NANO_CU(cudaSetDevice(d));
                stage.tracing=false;
                for(int j=0;j<chunks;++j) {
                    const int offset=j*stride, width=std::min(stride,count-1-offset);
                    if(d==0 && cancel) break;
                    const uint64_t seq=epoch+j+1;
                    if(d>0) {
                        std::unique_lock lock(mutex);
                        changed.wait(lock,[&]{return error || pending[d-1] || done[d-1];});
                        if(error || !pending[d-1]) break;
                        require(pending[d-1]==j+1,"prefill input out of order");
                        input(d,nullptr,width,seq);
                        pending[d-1]=0;
                        lock.unlock();
                        changed.notify_all();
                    } else {
                        input(0,tokens+offset,width,seq);
                    }
                    stage.tracing=profile && j%16==8;
                    for(auto& l:stage.layers) {
                        if(stage.tracing) stage.mark(l.block,0);
                        stage.forward(l,pool,pos+offset,width,true);
                        if(stage.tracing) stage.mark(l.block,6);
                    }
                    if(cuts[j]) transfer_state(d,*cuts[j],true);
                    if(stage.tracing) {
                        NANO_CU(cudaStreamSynchronize(stage.stream));
                        float ms[7]={};
                        for(auto& l:stage.layers) {
                            auto& e=stage.events[l.block];
                            auto measure=[&](int i,int start,int end) {
                                float time=0;
                                NANO_CU(cudaEventElapsedTime(&time,e[start],e[end]));
                                ms[i]+=time;
                            };
                            measure(0,0,1);
                            measure(l.linear?1:6,1,2);
                            if(!l.bank) measure(2,2,6);
                            else for(int i=2;i<6;++i) measure(i,i,i+1);
                        }
                        std::fprintf(stderr,"[nano] prefill stage=%d pos=%d n=%d ms route=%.2f gdp=%.2f ffn=%.2f plan=%.2f experts=%.2f merge=%.2f dsa=%.2f\n",
                                     d,pos+offset,width,ms[0],ms[1],ms[2],ms[3],ms[4],ms[5],ms[6]);
                    }
                    NANO_CU(cudaGetLastError());
                    if(d<3) {
                        std::unique_lock lock(mutex);
                        changed.wait(lock,[&]{return error || !pending[d];});
                        if(error) break;
                        send(d,width,seq);
                        pending[d]=j+1;
                        lock.unlock();
                        changed.notify_all();
                    } else ++made;
                }
                if(d<3) {
                    {std::lock_guard lock(mutex); done[d]=true;}
                    changed.notify_all();
                }
            } catch(...) {
                {std::lock_guard lock(mutex); if(!error) error=std::current_exception();}
                changed.notify_all();
            }
        }
    }
    if(error) {
        // Retire outstanding posts so a failed request cannot strand a slot.
        for(int d=1;d<4;++d) if(pending[d-1]) {
            auto seq=epoch+pending[d-1];
            auto s=stages[d]->stream;
            auto& link=*links[d-1];
            if(link.wait_device(d,seq,s)) link.release(d,seq,s);
        }
        epoch+=chunks;
        std::rethrow_exception(error);
    }
    epoch+=made;
    const int processed=std::min(count-1,made*stride);
    pos+=processed;
    snapshots.erase(snapshots.upper_bound(pos),snapshots.end());
    trim_prefix();
    return processed;
}
} // namespace strata::nano
