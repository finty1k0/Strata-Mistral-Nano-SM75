#include "model.hpp"
#include "strata/mgpu/probe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <string>
#include <utility>

namespace strata::nano {
namespace {
constexpr double GiB=1073741824.;
using Profile=std::array<Popularity,Layers>;

Profile read_profile(const std::string& path) {
    Profile freq{};
    if(path.empty() || !std::filesystem::exists(path)) return freq;
    std::ifstream file(path);
    std::string format;
    require(bool(file>>format) && format=="nano-preview-v1","invalid expert profile "+path);
    for(auto& layer:freq)
        for(auto& n:layer) require(bool(file>>n),"truncated expert profile "+path);
    return freq;
}

std::vector<int> boundaries(int cards) {
    switch(cards) {
        case 4: return {0,11,20,29,40}; // seven MoEs and two sparse attention layers per card
        case 3: return {0,14,26,40};
        case 2: return {0,20,40};
        case 1: return {0,40};
        default: throw std::runtime_error("use 1 to 4 CUDA devices");
    }
}
} // namespace

void Layer::load(Checkpoint& src, DeviceArena& arena, int idx, int sub,
                 const Options& opt, Parallel* team) {
    block=idx;
    linear=Pattern[sub]=='M';
    const auto prefix="layers."+std::to_string(sub)+".";
    const auto att=prefix+"attention.";
    auto get=[&](const std::string& k,int rows,int cols=0) {
        return src.matrix(arena,att+k+".weight",rows,cols);
    };
    attention=src.wide(arena,prefix+"attention_connection.reader",prefix+"attention_norm",
                       prefix+"attention_connection.writer");
    if (linear) {
        if(team) {
            qkvg=team->load(src,{{att+"wq.weight",QDim},{att+"wk.weight",KDim},
                                {att+"wv.weight",VDim},{att+"wo_gate.weight",GDPOut}},D);
        } else {
            wq=get("wq",QDim,D); wk=get("wk",KDim,D); wv=get("wv",VDim,D);
            gate_g=get("wo_gate",GDPOut,D);
        }
        wo=get("wo",D,GDPOut);
        decay=get("w_decay",Heads,D); beta=get("w_beta",Heads*Steps,D);
        g.cq=get("q_conv1d",QDim,4); g.ck=get("k_conv1d",KDim,4); g.cv=get("v_conv1d",VDim,4);
        g.a_log=src.matrix(arena,att+"decay.A_log",Heads);
        g.dt=src.matrix(arena,att+"decay.dt_bias",Heads);
        g.norm=get("o_norm",GDPOut);
        g.history=arena.reserve<float>(ConvDim*3);
        g.state=arena.reserve<float>(Heads*V*K);
    } else {
        wq=get("wq",MQHeads*MQDim,D); wk=get("wk",MQDim,D); wv=get("wv",MQDim,D);
        wo=get("wo",D,MQHeads*MQDim);
        iq=get("indexer.wq_b",IndexHeads*IndexDim,D);
        ik=get("indexer.wk",IndexDim,D);
        iw=get("indexer.weights_proj",IndexHeads,D);
        inq=get("indexer.q_input_norm",D); ink=get("indexer.k_norm",IndexDim);
        ibq=src.matrix(arena,att+"indexer.q_input_norm.bias",D);
        ibk=src.matrix(arena,att+"indexer.k_norm.bias",IndexDim);
        kv=arena.reserve<BF>(size_t(opt.context)*(2*MQDim+IndexDim));
    }
    // In consolidated weights, a '-' FFN has its own sublayer number, but
    // an 'E' FFN is stored under the preceding mixer. Both belong to this block.
    char f=Pattern[sub+1];
    if(f!='-' && f!='E') return;
    std::string p=f=='-' ? "layers."+std::to_string(sub+1)+"." : prefix;
    ffn=src.wide(arena,p+"ffn_connection.reader",p+"ffn_norm",p+"ffn_connection.writer");
    if(f=='-') {
        if(team) {
            dense_in=team->load(src,{{p+"ffn.ffn.w1.weight",12288}},D);
            dense_out=team->load(src,{{p+"ffn.ffn.w2.weight",D}},12288);
        } else {
            w1=src.matrix(arena,p+"ffn.ffn.w1.weight",12288,D);
            w2=src.matrix(arena,p+"ffn.ffn.w2.weight",D,12288);
        }
    } else {
        w1=src.matrix(arena,p+"shared_experts.w1.weight",FF,D);
        w2=src.matrix(arena,p+"shared_experts.w2.weight",D,FF);
        shortcut=src.wide(arena,p+"shortcut_moe_reader",p+"shortcut_moe_pre_norm");
        gate=src.matrix(arena,p+"gate.weight",Experts,D);
        down=src.matrix(arena,p+"routed_expert_down_proj.weight",Latent,D);
        up=src.matrix(arena,p+"routed_expert_up_proj.weight",D,Latent);
        norm=src.matrix(arena,p+"routed_expert_norm.weight",Latent);
        bank=std::make_unique<ExpertBank>();
        expert_prefix=p;
    }
}
void Layer::reset(Stream stream) const {
    if(linear) {
        NANO_CU(cudaMemsetAsync(g.state,0,Heads*V*K*sizeof(float),stream));
        NANO_CU(cudaMemsetAsync(g.history,0,ConvDim*3*sizeof(float),stream));
    }
    // KV rows are overwritten before the valid sequence length grows.
}

Stage::Stage(int device,int context,int capacity) : arena(device) {
    NANO_CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    NANO_CU(cudaEventCreateWithFlags(&routed,cudaEventDisableTiming));
    NANO_CU(cudaMallocHost(&host,capacity*sizeof(Routing)));
    NANO_CU(cudaMallocHost(&partial,capacity*Latent*sizeof(float)));
    t=arena.reserve<Scratch>(capacity);
    outgoing=arena.reserve<float>(capacity*Boundary);
    if(capacity>MaxChunk) weights=arena.reserve<Slice>(capacity);
    work.probs=arena.reserve<float>(MQHeads*SparseK*capacity);
    if(context>SparseK) {
        int items=std::max(context,WarmLimit*capacity);
        work.sort_items=items;
        work.scores=arena.reserve<float>(items);
        work.sorted_scores=arena.reserve<float>(items);
        work.indices=arena.reserve<int>(items);
        work.selected=arena.reserve<int>(items);
        work.temp_bytes=gpu::sort_bytes(context);
        work.offsets=arena.reserve<int>(capacity+1);
        work.temp_bytes=std::max(work.temp_bytes,gpu::segmented_bytes(WarmLimit,capacity));
        work.temp=arena.reserve<Byte>(work.temp_bytes);
    }
}
Stage::~Stage() {
    cudaSetDevice(arena.device);
    cudaStreamSynchronize(stream);
    for(auto& row:events) for(auto e:row) if(e) cudaEventDestroy(e);
    if(head_end) cudaEventDestroy(head_end);
    cudaFreeHost(partial);
    cudaFreeHost(host);
    cudaEventDestroy(routed);
    cudaStreamDestroy(stream);
}

void Stage::mark(int layer,int point) {
    auto& event=events[layer][point];
    if(!event) NANO_CU(cudaEventCreate(&event));
    NANO_CU(cudaEventRecord(event,stream));
}

void Stage::forward(Layer& l, HostPool& pool, int pos, int n, bool piped) {
    // Share each dense weight load across n tokens. Only recurrent state and
    // causal attention advance sequentially. Scratch rows have a constant stride.
    auto mv=[&](const BF* w,int rows,int k,const float* x,float* y) {
        if(n>MaxChunk) team->dense().run(w,rows,k,x,y,n,stream);
        else gpu::gemv(w,rows,k,x,y,stream,n);
    };
    if(l.bank) {
        // The shortcut reads the incoming residual, not the mixer's output.
        gpu::read(l.shortcut,t->residual,t->shortcut,stream,n);
        mv(l.gate,Experts,D,t->shortcut,t->route.logits);
        mv(l.down,Latent,D,t->shortcut,t->route.input);
        NANO_CU(cudaMemcpy2DAsync(host,sizeof(Routing),&t->route,sizeof(Scratch),
                                  sizeof(Routing),n,cudaMemcpyDeviceToHost,stream));
        NANO_CU(cudaEventRecord(routed,stream));
    }
    if(tracing) mark(l.block,1);
    gpu::read(l.attention,t->residual,t->normalized,stream,n);
    if(l.linear) {
        if(team) team->run(l.qkvg,t->normalized,t->qkv,n,stream);
        else {
            mv(l.wq,QDim,D,t->normalized,t->qkv);
            mv(l.wk,KDim,D,t->normalized,t->qkv+QDim);
            mv(l.wv,VDim,D,t->normalized,t->qkv+QDim+KDim);
            mv(l.gate_g,GDPOut,D,t->normalized,t->qkv+ConvDim);
        }
        mv(l.decay,Heads,D,t->normalized,t->decay);
        mv(l.beta,Heads*Steps,D,t->normalized,t->beta);
        gpu::gdp(l.g,t,stream,n);
        mv(l.wo,D,GDPOut,t->mixer,t->update);
    } else {
        mv(l.wq,MQHeads*MQDim,D,t->normalized,t->qkv);
        mv(l.wk,MQDim,D,t->normalized,t->qkv+MQHeads*MQDim);
        mv(l.wv,MQDim,D,t->normalized,t->qkv+(MQHeads+1)*MQDim);
        mv(l.ik,IndexDim,D,t->normalized,t->index_key);
        gpu::layer_norm(t->index_key,t->index_key,l.ink,l.ibk,IndexDim,stream,n);
        if(pos+n>SparseK) {
            gpu::layer_norm(t->index_input,t->normalized,l.inq,l.ibq,D,stream,n);
            mv(l.iq,IndexHeads*IndexDim,D,t->index_input,t->index_query);
            mv(l.iw,IndexHeads,D,t->normalized,t->index_weights);
        }
        if(n>MaxChunk) gpu::attention(t,work,l.kv,pos,stream,n);
        else for(int j=0;j<n;++j) gpu::attention(t+j,work,l.kv,pos+j,stream);
        mv(l.wo,D,MQHeads*MQDim,t->mixer,t->update);
    }
    gpu::write(l.attention,t->residual,t->update,nullptr,stream,n);
    if(tracing) mark(l.block,2);
    if(!l.w1 && !l.dense_in.rows) return;
    gpu::read(l.ffn,t->residual,t->normalized,stream,n);
    int width=l.bank ? FF : 12288;
    if(l.dense_in.rows) team->run(l.dense_in,t->normalized,t->ff,n,stream);
    else mv(l.w1,width,D,t->normalized,t->ff);
    gpu::activate(t->ff,width,stream,n);
    if(l.dense_out.rows) team->run(l.dense_out,t->ff,t->shared,n,stream);
    else mv(l.w2,D,width,t->ff,t->shared);
    if(l.bank) {
        if(tracing) mark(l.block,3);
        NANO_CU(cudaEventSynchronize(routed));
        Dispatch jobs[Large];
        HotBatch batch{};
        for(int j=0;j<n;++j) {
            if(n>MaxChunk) {
                jobs[j]=l.bank->select_wide(host[j].logits);
                continue;
            }
            jobs[j]=l.bank->select(host[j].logits);
            if(piped) batch.jobs[j]=jobs[j].gpu;
            else if(peer_experts) team->experts(jobs[j].gpu,t+j,stream);
            else gpu::experts(jobs[j].gpu,t+j,stream);
        }
        if(tracing) mark(l.block,4);
        if(n>MaxChunk) {
            WorkList* list=team->work_list();
            Plan plan{0,0,list};
            int current[Experts]{},fill[Experts]{};
            for(int j=0;j<n;++j) {
                const Slice& hot=jobs[j].gpu.selected;
                list->reduce[j]=hot;
                for(int h=0;h<hot.n;++h) {
                    int e=hot.slot[h];
                    if(!fill[e]) {
                        current[e]=plan.groups++;
                        auto& g=list->groups[current[e]];
                        g.matrix=l.bank->matrix(e);
                        std::fill_n(g.ids,8,-1);
                    }
                    const int id=j*Top+h;
                    list->groups[current[e]].ids[fill[e]]=id;
                    list->order[plan.jobs++]=id;
                    fill[e]=(fill[e]+1)%8;
                }
            }
            team->run_grouped(plan,t,n,stream);
            NANO_CU(cudaMemcpyAsync(weights,list->reduce,n*sizeof(Slice),cudaMemcpyHostToDevice,stream));
            pool.batch(*l.bank,jobs,host,partial,n);
            NANO_CU(cudaMemcpy2DAsync(t->cold,sizeof(Scratch),partial,Latent*sizeof(float),
                                     Latent*sizeof(float),n,cudaMemcpyHostToDevice,stream));
            if(tracing) mark(l.block,5);
            wide_merge(t,l.norm,n,weights,stream);
        } else if(piped) {
            require(n==MaxChunk,"incomplete pipeline batch");
            if(peer_experts) team->experts_batch(batch,t,stream);
            else gpu::experts_batch(batch,t,stream);
            pool.batch(*l.bank,jobs,host,partial,n);
            NANO_CU(cudaMemcpy2DAsync(t->cold,sizeof(Scratch),partial,Latent*sizeof(float),
                                     Latent*sizeof(float),n,cudaMemcpyHostToDevice,stream));
            gpu::combine_batch(batch,t,l.norm,stream);
        } else for(int j=0;j<n;++j) {
            auto* result=partial+j*Latent;
            pool.run(*l.bank,jobs[j].cpu,host[j].input,result);
            NANO_CU(cudaMemcpyAsync(t[j].cold,result,Latent*sizeof(float),cudaMemcpyHostToDevice,stream));
            if(tracing) mark(l.block,5);
            gpu::combine(jobs[j].gpu,t+j,l.norm,stream);
        }
        mv(l.up,D,Latent,t->latent,t->update);
    }
    gpu::write(l.ffn,t->residual,t->shared,l.bank ? t->update : nullptr,stream,n);
}

Model::Model(const Options& options) : opt(options),pool(opt.threads),logits(Vocab) {
    const char* setting=std::getenv("NANO_DECODE_TRACE");
    timing=setting && std::string(setting)=="1";
    auto started=std::chrono::steady_clock::now();
    require(opt.context>0 && opt.context<=1048576,"context must be in [1,1048576]");
    require(opt.slots>=0 && opt.slots<=Experts,"hot count must be in [0,512]");
    require(opt.vision_device>=-1 && opt.vision_device<opt.devices,"invalid vision device");
    auto cuts=boundaries(opt.devices);
    auto freq=read_profile(opt.profile);
    Checkpoint source(opt.model);
    int visible=0;
    NANO_CU(cudaGetDeviceCount(&visible));
    require(visible>=opt.devices,"too few visible CUDA devices");
    mgpu::ProbeOptions probe;
    for(int i=0;i<opt.devices;++i) probe.devices.push_back(i);
    probe.doorbell=false;
    probe.allow_p2p=!opt.host_staged;
    probe.measure=opt.devices>1 && !opt.host_staged;
    probe.bw_bytes=8u<<20;
    probe.reps=2;
    probe.lat_samples=24;
    probe.keep_peer_access=opt.parallel_dense && opt.devices==4 && !opt.host_staged;
    auto devices=mgpu::probe(probe);
    require(int(devices.size())==opt.devices,"topology probe could not enumerate all cards");
    for(int d=0;d<opt.devices;++d) {
        require(devices.dev(d).ordinal==d && devices.dev(d).arch>=75,"expected ordered SM75+ GPUs");
        if(d) {
            std::string why;
            mgpu::TransportOptions transport;
            transport.capacity_bytes=(opt.wide?Large:MaxChunk)*Boundary*sizeof(float);
            auto link=mgpu::make_transport(devices,d-1,d,
                opt.host_staged ? mgpu::Mode::HostStaged : mgpu::Mode::PeerCopy,transport,&why);
            require(bool(link),"cannot open GPU transport: "+why);
            std::fprintf(stderr,"[nano] GPU %d -> %d %s %s\n",d-1,d,mgpu::mode_name(link->mode()),why.c_str());
            links.push_back(std::move(link));
        }
    }
    bool split=probe.keep_peer_access;
    for(size_t i=0;i<devices.size() && split;++i)
        for(size_t j=0;j<devices.size();++j) if(i!=j) {
            const auto& l=devices.link(i,j);
            if(!l.data_ok || !l.topology_safe || !l.can_access || l.gbps_p2p<4.0 ||
               (l.path!=mgpu::Path::P2PDirect && l.path!=mgpu::Path::P2PNvlink)) split=false;
        }
    if(opt.parallel_dense)
        std::fprintf(stderr,"[nano] parallel dense: %s\n",split ? "4 GPUs" : "fallback to local matrices");
    opt.wide=opt.wide && split && opt.pipeline && opt.peer_experts && opt.elastic_experts &&
             opt.context>WarmLimit;
    std::fprintf(stderr,"[nano] routed GPU decode: %s\n",gpu::tensor_decode()?"INT8 IMMA":"INT8 DP4A");
    int sub=0;
    std::fprintf(stderr,"[nano] context %d, base slots %d\n",opt.context,opt.slots);
    for(int d=0;d<opt.devices;++d) {
        auto& stage=*stages.emplace_back(std::make_unique<Stage>(d,opt.context,opt.wide?Large:MaxChunk));
        auto& a=stage.arena;
        if(split) stage.team=std::make_unique<Parallel>(a);
        stage.peer_experts=split && opt.peer_experts;
        if(stage.peer_experts) stage.team->enable_experts();
        if(opt.wide) stage.team->enable_wide();
        if(d==0) embedding=source.matrix(a,"tok_embeddings.weight",Vocab,D);
        for(int i=cuts[d];i<cuts[d+1];++i) {
            require(Pattern[sub]=='M' || Pattern[sub]=='*',"bad layer boundary");
            std::fprintf(stderr,"[nano] GPU %d loading block %d/%d, sublayer %d\n",d,i+1,Layers,sub);
            stage.layers.emplace_back().load(source,a,i,sub,opt,stage.team.get());
            ++sub;
            if(Pattern[sub]=='E' || Pattern[sub]=='-') ++sub;
        }
        if(d+1==opt.devices) {
            final_read=source.wide(a,"wide_residual_readout","norm");
            if(split) split_head=stage.team->load(source,{{"output.weight",Vocab}},D);
            else head=source.matrix(a,"output.weight",Vocab,D);
            device_logits=a.reserve<float>(Vocab);
            best=a.reserve<int>(256);
            if(timing) NANO_CU(cudaEventCreate(&stage.head_end));
        }
        NANO_CU(cudaDeviceSynchronize());
        size_t available=0,total=0;
        NANO_CU(cudaMemGetInfo(&available,&total));
        std::fprintf(stderr,"[nano] GPU %d blocks %d..%d local %.3f GiB, remote %.3f GiB, free %.3f GiB\n",
                     d,cuts[d],cuts[d+1]-1,a.used/GiB,stage.team?stage.team->remote_bytes()/GiB:0.,available/GiB);
    }
    if(split) for(int d=0;d<4;++d) {
        NANO_CU(cudaSetDevice(d));
        NANO_CU(cudaDeviceSynchronize());
    }
    require(sub==72,"incomplete model");
    if(opt.vision_device>=0) {
        vision=std::make_unique<VisionEncoder>(source,opt.vision_device,opt.wide);
        size_t free=0,total=0;
        if(opt.wide) std::fprintf(stderr,"[nano] Pixtral projections streamed from RAM\n");
        NANO_CU(cudaMemGetInfo(&free,&total));
        std::fprintf(stderr,"[nano] Pixtral on GPU %d: %.3f GiB static GPU weights, %.3f GiB free\n",
                     vision->device(),vision->bytes()/GiB,free/GiB);
    }
    // Plan after allocating the complete context, dense shards, transport
    // buffers and vision tower. Each destination serves exactly one stage.
    size_t cold_bytes=0;
    for(auto& stage:stages) {
        int owner=stage->arena.device;
        int target=stage->peer_experts ? stage->team->expert_device() : owner;
        auto& a=stages[target]->arena;
        NANO_CU(cudaSetDevice(target));
        size_t free=0,total=0;
        NANO_CU(cudaMemGetInfo(&free,&total));
        int n=0;
        for(auto& l:stage->layers) if(l.bank) ++n;
        int slots=opt.slots;
        if(stage->peer_experts && opt.elastic_experts && n>0) {
            // Additional room for the full 1540x1540 image workspace on
            // the encoder GPU and projected image vectors on the first GPU.
            size_t reserve=size_t(1152+(target==opt.vision_device ? 1408 : 0)
                                  +(target==0 ? 128 : 0))<<20;
            if(opt.wide) reserve=size_t(496+(target==opt.vision_device ? 1496 : 0)
                                           +(target==0 ? 192 : 0))<<20;
            int fit=free>reserve ? int((free-reserve)/(n*ExpertBytes)) : 0;
            slots=std::min(Experts,fit/8*8);
            require(slots>=opt.slots,"insufficient GPU room for base expert slots plus reserved workspace");
        }
        BF* caches[2]{};
        int nc=0,nb=0;
        if(opt.wide) {
            for(auto& layer:stages[target]->layers) if(layer.kv && nc<2) caches[nc++]=layer.kv;
            require(nc==2 && n==7,"unexpected wide prefill layout");
        }
        for(auto& l:stage->layers) if(l.bank) {
            l.bank->load(source,a,l.expert_prefix,slots,freq[l.block]);
            if(opt.wide) {
                constexpr size_t row=2*MQDim+IndexDim;
                const size_t bytes=(opt.context-WarmLimit)*row*sizeof(BF);
                int count=int(bytes/((nb<3 ? 3 : 4)*ExpertBytes));
                auto* begin=reinterpret_cast<Byte*>(caches[nb<3 ? 0 : 1]+WarmLimit*row);
                l.bank->extend(begin,count,(nb<3?nb:nb-3)*count);
                ++nb;
            }
            l.bank->counts=freq[l.block];
        }
        NANO_CU(cudaDeviceSynchronize());
        cold_bytes+=size_t(n)*(Experts-slots)*ExpertBytes;
        NANO_CU(cudaMemGetInfo(&free,&total));
        std::fprintf(stderr,"[nano] stage %d experts GPU %d: %d x %d slots, free %.3f GiB\n",
                     owner,target,n,slots,free/GiB);
    }
    std::fprintf(stderr,"[nano] cold experts %.3f GiB\n",cold_bytes/GiB);
    reset();
    auto sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::fprintf(stderr,"[nano] loaded 40 blocks in %.2f s\n",sec);
}

void Model::clear_prefix() {
    snapshots.clear();
    prefix.clear();
    prefix_key.clear();
    caching=false;
}

void Model::transfer_state(int device, State& snapshot, bool save) {
    NANO_CU(cudaSetDevice(device));
    auto& stage=*stages[device];
    auto& data=snapshot[device];
    constexpr size_t state=Heads*V*K, history=ConvDim*3;
    size_t size=0;
    for(auto& l:stage.layers) if(l.linear) size+=state+history;
    if(save) data.resize(size);
    require(data.size()==size,"incomplete prefix state");
    size_t offset=0;
    auto copy=[&](float* gpu,size_t n) {
        float* host=data.data()+offset;
        NANO_CU(cudaMemcpyAsync(save ? host : gpu,save ? gpu : host,n*sizeof(float),
            save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice,stage.stream));
        offset+=n;
    };
    for(auto& l:stage.layers) if(l.linear) {
        copy(l.g.state,state);
        copy(l.g.history,history);
    }
    NANO_CU(cudaStreamSynchronize(stage.stream));
}

void Model::trim_prefix() {
    // Bound host memory to 16 snapshots (~483 MiB), keeping early and recent cuts.
    while(snapshots.size()>16) {
        auto victim=std::next(snapshots.begin());
        int distance=opt.context+1;
        for(auto it=victim;std::next(it)!=snapshots.end();++it) {
            int gap=std::next(it)->first-std::prev(it)->first;
            if(gap<distance) {distance=gap; victim=it;}
        }
        snapshots.erase(victim);
    }
}

int Model::begin_prompt(const std::vector<int>& tokens,const std::vector<Image>& images,
                        bool enabled,const std::string& key) {
    if(!enabled || !images.empty() || prefix_key!=key) clear_prefix();
    caching=enabled && images.empty();
    reset(images);
    if(!caching) return 0;
    prefix_key=key;
    int match=0;
    // Always run at least one input token to compute fresh logits.
    while(match+1<int(tokens.size()) && match<int(prefix.size()) &&
          prefix[match]==tokens[match]) ++match;
    snapshots.erase(snapshots.upper_bound(match),snapshots.end());
    if(!snapshots.empty()) {
        auto& [at,snap]=*snapshots.rbegin();
        for(int d=0;d<opt.devices;++d) transfer_state(d,snap,false);
        pos=at;
    }
    prefix=tokens;
    return pos;
}

void Model::checkpoint() {
    if(!caching || !pos || snapshots.count(pos)) return;
    auto& state=snapshots[pos];
    for(int d=0;d<opt.devices;++d) transfer_state(d,state,true);
    trim_prefix();
}

void Model::complete(const std::vector<int>& generated) {
    if(!caching) return;
    // The last sampled token (often EOS) has not gone through the model.
    if(pos<int(prefix.size())) {
        // A cancelled pipeline drains submitted work. Keep only complete cuts.
        prefix.resize(pos);
        snapshots.erase(snapshots.upper_bound(pos),snapshots.end());
        return;
    }
    if(!generated.empty()) prefix.insert(prefix.end(),generated.begin(),generated.end()-1);
    require(pos==int(prefix.size()),"prefix position mismatch");
    checkpoint();
}

void Model::reset(const std::vector<Image>& images) {
    pos=0;
    samples=0;
    std::fill_n(timing_ms,8,0.);
    image_arena.reset();
    visual_features=nullptr;
    visual_cursor=visual_count=0;
    if(!images.empty()) {
        require(bool(vision),"vision is disabled");
        for(const auto& img:images) visual_count+=img.tokens();
        image_arena=std::make_unique<DeviceArena>(0);
        visual_features=image_arena->reserve<float>(size_t(visual_count)*D);
        size_t offset=0;
        for(const auto& img:images) {
            auto rows=vision->encode(img);
            require(rows.size()==size_t(img.tokens())*D,"Pixtral feature count mismatch");
            NANO_CU(cudaSetDevice(0));
            NANO_CU(cudaMemcpy(visual_features+offset,rows.data(),rows.size()*sizeof(float),
                               cudaMemcpyHostToDevice));
            offset+=rows.size();
        }
        NANO_CU(cudaDeviceSynchronize());
    }
    for(auto& stage:stages) {
        NANO_CU(cudaSetDevice(stage->arena.device));
        for(auto& l:stage->layers) l.reset(stage->stream);
    }
}
void Model::input(int d,const int* tokens,int n,uint64_t seq) {
    auto& stage=*stages[d];
    auto s=stage.stream;
    auto* t=stage.t;
    constexpr size_t bytes=Boundary*sizeof(float);
    if(!d) {
        for(int j=0;j<n;++j) {
            if(tokens[j]==Img && visual_cursor<visual_count)
                load_visual_token(visual_features+size_t(visual_cursor++)*D,t[j].residual,s);
            else gpu::embed(embedding,tokens[j],t[j].residual,s);
        }
    } else {
        auto& link=*links[d-1];
        if(!link.wait_device(d,seq,s)) throw std::runtime_error(link.last_error());
        NANO_CU(cudaMemcpy2DAsync(t->residual,sizeof(Scratch),link.recv_buffer(d,seq),bytes,
                                  bytes,n,cudaMemcpyDeviceToDevice,s));
        if(!link.release(d,seq,s)) throw std::runtime_error(link.last_error());
    }
}

void Model::send(int d,int n,uint64_t seq) {
    auto& stage=*stages[d];
    auto s=stage.stream;
    auto* t=stage.t;
    constexpr size_t bytes=Boundary*sizeof(float);
    if(n>1) NANO_CU(cudaMemcpy2DAsync(stage.outgoing,bytes,t->residual,sizeof(Scratch),
                                     bytes,n,cudaMemcpyDeviceToDevice,s));
    if(!links[d]->post(d,n>1 ? stage.outgoing : t->residual,n*bytes,seq,s))
        throw std::runtime_error(links[d]->last_error());
}

const std::vector<float>& Model::process(const int* tokens, int n, bool need_logits, int* greedy_id) {
    require(n==1 || n==2 || n==4 || n==8,"invalid chunk size");
    for(int i=0;i<n;++i) require(tokens[i]>=0 && tokens[i]<Vocab,"invalid token");
    require(pos+n<=opt.context,"context exhausted");
    mark_kv_write(pos+n);
    ++epoch;
    const bool trace=timing && need_logits && n==1 && pos>0 && epoch%16==0;
    auto begin=std::chrono::steady_clock::time_point{};
    if(trace) begin=std::chrono::steady_clock::now();
    for(int d=0;d<opt.devices;++d) {
        auto& stage=*stages[d];
        NANO_CU(cudaSetDevice(d));
        auto s=stage.stream;
        auto* t=stage.t;
        input(d,tokens,n,epoch);
        stage.tracing=trace;
        for(auto& l:stage.layers) {
            if(trace) stage.mark(l.block,0);
            stage.forward(l,pool,pos,n);
            if(trace) stage.mark(l.block,6);
        }
        NANO_CU(cudaGetLastError());
        if(d+1<opt.devices) {
            send(d,n,epoch);
        } else if(need_logits) {
            t+=n-1;
            gpu::read(final_read,t->residual,t->normalized,s);
            if(stage.team) stage.team->run(split_head,t->normalized,device_logits,1,s);
            else gpu::gemv(head,Vocab,D,t->normalized,device_logits,s);
            if(greedy_id) {
                gpu::greedy(device_logits,best,s);
                NANO_CU(cudaMemcpyAsync(greedy_id,best,sizeof(int),cudaMemcpyDeviceToHost,s));
            } else {
                NANO_CU(cudaMemcpyAsync(logits.data(),device_logits,Vocab*sizeof(float),cudaMemcpyDeviceToHost,s));
            }
            if(trace) NANO_CU(cudaEventRecord(stage.head_end,s));
            NANO_CU(cudaStreamSynchronize(s));
            if(greedy_id && *greedy_id<0) throw std::runtime_error("nonfinite output logits");
        }
    }
    if(trace) {
        timing_ms[7]+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        auto add=[&](int idx,cudaEvent_t a,cudaEvent_t b) {
            float ms=0;
            NANO_CU(cudaEventElapsedTime(&ms,a,b));
            timing_ms[idx]+=ms;
        };
        for(const auto& stage:stages) {
            NANO_CU(cudaSetDevice(stage->arena.device));
            for(const auto& l:stage->layers) {
                auto& e=stage->events[l.block];
                add(0,e[0],e[1]); add(1,e[1],e[2]);
                if(l.bank) {
                    for(int i=2;i<6;++i) add(i,e[i],e[i+1]);
                } else add(2,e[2],e[6]);
            }
            if(stage->head_end) add(6,stage->events[Layers-1][6],stage->head_end);
        }
        ++samples;
    }
    pos+=n;
    return logits;
}

Counts Model::counts() const {
    Counts value;
    for(const auto& s:stages) for(const auto& l:s->layers) if(l.bank) {
        value.hot+=l.bank->hits;
        value.total+=std::accumulate(l.bank->counts.begin(),l.bank->counts.end(),uint64_t(0));
    }
    return value;
}
void Model::save_profile() const {
    if(samples) {
        std::fprintf(stderr,"[nano] samples=%d ms/token",samples);
        const char* labels[]={"route","mixer","ffn","hot","cold_wait","merge","head","wall"};
        for(int i=0;i<8;++i) std::fprintf(stderr," %s=%.3f",labels[i],timing_ms[i]/samples);
        std::fprintf(stderr,"\n");
    }
    if(opt.profile.empty()) return;
    std::string temp=opt.profile+".tmp";
    std::ofstream out(temp);
    out<<"nano-preview-v1\n";
    for(const auto& s:stages) for(const auto& l:s->layers) {
        Popularity empty{};
        for(auto n:l.bank ? l.bank->counts : empty) out<<n<<' ';
        out<<'\n';
    }
    out.close();
    require(out.good(),"cannot save expert profile "+temp);
    std::filesystem::rename(temp,opt.profile);
}
} // namespace strata::nano
