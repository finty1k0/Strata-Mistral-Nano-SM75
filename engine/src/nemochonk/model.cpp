#include "model.hpp"
#include "strata/mgpu/probe.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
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
                 const Options& opt, const Popularity& freq) {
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
        wq=get("wq",QDim,D); wk=get("wk",KDim,D); wv=get("wv",VDim,D);
        gate_g=get("wo_gate",GDPOut,D); wo=get("wo",D,GDPOut);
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
        w1=src.matrix(arena,p+"ffn.ffn.w1.weight",12288,D);
        w2=src.matrix(arena,p+"ffn.ffn.w2.weight",D,12288);
    } else {
        w1=src.matrix(arena,p+"shared_experts.w1.weight",FF,D);
        w2=src.matrix(arena,p+"shared_experts.w2.weight",D,FF);
        shortcut=src.wide(arena,p+"shortcut_moe_reader",p+"shortcut_moe_pre_norm");
        gate=src.matrix(arena,p+"gate.weight",Experts,D);
        down=src.matrix(arena,p+"routed_expert_down_proj.weight",Latent,D);
        up=src.matrix(arena,p+"routed_expert_up_proj.weight",D,Latent);
        norm=src.matrix(arena,p+"routed_expert_norm.weight",Latent);
        bank=std::make_unique<ExpertBank>();
        bank->load(src,arena,p,opt.slots,freq);
        bank->counts=freq;
    }
}
void Layer::reset(Stream stream) const {
    if(linear) {
        NANO_CU(cudaMemsetAsync(g.state,0,Heads*V*K*sizeof(float),stream));
        NANO_CU(cudaMemsetAsync(g.history,0,ConvDim*3*sizeof(float),stream));
    }
    // KV rows are overwritten before the valid sequence length grows.
}

Stage::Stage(int device,int context) : arena(device) {
    NANO_CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    NANO_CU(cudaEventCreateWithFlags(&routed,cudaEventDisableTiming));
    NANO_CU(cudaMallocHost(&host,MaxChunk*sizeof(Routing)));
    NANO_CU(cudaMallocHost(&partial,MaxChunk*Latent*sizeof(float)));
    t=arena.reserve<Scratch>(MaxChunk);
    outgoing=arena.reserve<float>(MaxChunk*Boundary);
    work.probs=arena.reserve<float>(MQHeads*SparseK);
    if(context>SparseK) {
        work.scores=arena.reserve<float>(context);
        work.sorted_scores=arena.reserve<float>(context);
        work.indices=arena.reserve<int>(context);
        work.selected=arena.reserve<int>(context);
        work.temp_bytes=gpu::sort_bytes(context);
        work.temp=arena.reserve<Byte>(work.temp_bytes);
    }
}
Stage::~Stage() {
    cudaSetDevice(arena.device);
    cudaStreamSynchronize(stream);
    cudaFreeHost(partial);
    cudaFreeHost(host);
    cudaEventDestroy(routed);
    cudaStreamDestroy(stream);
}

void Stage::forward(Layer& l, HostPool& pool, int pos, int n) {
    // Share each dense weight load across n tokens. Only recurrent state and
    // causal attention advance sequentially. Scratch rows have a constant stride.
    auto mv=[&](const BF* w,int rows,int k,const float* x,float* y) {
        gpu::gemv(w,rows,k,x,y,stream,n);
    };
    if(l.bank) {
        // The shortcut reads the incoming residual, not the mixer's output.
        for(int j=0;j<n;++j) gpu::read(l.shortcut,t[j].residual,t[j].shortcut,stream);
        mv(l.gate,Experts,D,t->shortcut,t->route.logits);
        mv(l.down,Latent,D,t->shortcut,t->route.input);
        NANO_CU(cudaMemcpy2DAsync(host,sizeof(Routing),&t->route,sizeof(Scratch),
                                  sizeof(Routing),n,cudaMemcpyDeviceToHost,stream));
        NANO_CU(cudaEventRecord(routed,stream));
    }
    for(int j=0;j<n;++j) gpu::read(l.attention,t[j].residual,t[j].normalized,stream);
    if(l.linear) {
        mv(l.wq,QDim,D,t->normalized,t->qkv);
        mv(l.wk,KDim,D,t->normalized,t->qkv+QDim);
        mv(l.wv,VDim,D,t->normalized,t->qkv+QDim+KDim);
        mv(l.gate_g,GDPOut,D,t->normalized,t->gate);
        mv(l.decay,Heads,D,t->normalized,t->decay);
        mv(l.beta,Heads*Steps,D,t->normalized,t->beta);
        for(int j=0;j<n;++j) gpu::gdp(l.g,t+j,stream);
        mv(l.wo,D,GDPOut,t->mixer,t->update);
    } else {
        mv(l.wq,MQHeads*MQDim,D,t->normalized,t->qkv);
        mv(l.wk,MQDim,D,t->normalized,t->qkv+MQHeads*MQDim);
        mv(l.wv,MQDim,D,t->normalized,t->qkv+(MQHeads+1)*MQDim);
        mv(l.ik,IndexDim,D,t->normalized,t->index_key);
        for(int j=0;j<n;++j)
            gpu::layer_norm(t[j].index_key,t[j].index_key,l.ink,l.ibk,IndexDim,stream);
        if(pos+n>SparseK) {
            for(int j=0;j<n;++j) gpu::layer_norm(t[j].index_input,t[j].normalized,l.inq,l.ibq,D,stream);
            mv(l.iq,IndexHeads*IndexDim,D,t->index_input,t->index_query);
            mv(l.iw,IndexHeads,D,t->normalized,t->index_weights);
        }
        for(int j=0;j<n;++j) gpu::attention(t+j,work,l.kv,pos+j,stream);
        mv(l.wo,D,MQHeads*MQDim,t->mixer,t->update);
    }
    for(int j=0;j<n;++j) gpu::write(l.attention,t[j].residual,t[j].update,nullptr,stream);
    if(!l.w1) return;
    for(int j=0;j<n;++j) gpu::read(l.ffn,t[j].residual,t[j].normalized,stream);
    int width=l.bank ? FF : 12288;
    mv(l.w1,width,D,t->normalized,t->ff);
    for(int j=0;j<n;++j) gpu::activate(t[j].ff,width,stream);
    mv(l.w2,D,width,t->ff,t->shared);
    if(l.bank) {
        NANO_CU(cudaEventSynchronize(routed));
        Dispatch jobs[MaxChunk];
        for(int j=0;j<n;++j) {
            jobs[j]=l.bank->select(host[j].logits);
            gpu::experts(jobs[j].gpu,t+j,stream);
        }
        for(int j=0;j<n;++j) {
            auto* result=partial+j*Latent;
            pool.run(*l.bank,jobs[j].cpu,host[j].input,result);
            NANO_CU(cudaMemcpyAsync(t[j].cold,result,Latent*sizeof(float),cudaMemcpyHostToDevice,stream));
            gpu::combine(jobs[j].gpu,t+j,l.norm,stream);
        }
        mv(l.up,D,Latent,t->latent,t->update);
    }
    for(int j=0;j<n;++j)
        gpu::write(l.ffn,t[j].residual,t[j].shared,l.bank ? t[j].update : nullptr,stream);
}

Model::Model(const Options& options) : opt(options),pool(opt.threads),logits(Vocab) {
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
    auto devices=mgpu::probe(probe);
    require(int(devices.size())==opt.devices,"topology probe could not enumerate all cards");
    for(int d=0;d<opt.devices;++d) {
        require(devices.dev(d).ordinal==d && devices.dev(d).arch>=75,"expected ordered SM75+ GPUs");
        if(d) {
            std::string why;
            mgpu::TransportOptions transport;
            transport.capacity_bytes=MaxChunk*Boundary*sizeof(float);
            auto link=mgpu::make_transport(devices,d-1,d,
                opt.host_staged ? mgpu::Mode::HostStaged : mgpu::Mode::PeerCopy,transport,&why);
            require(bool(link),"cannot open GPU transport: "+why);
            std::fprintf(stderr,"[nano] GPU %d -> %d %s %s\n",d-1,d,mgpu::mode_name(link->mode()),why.c_str());
            links.push_back(std::move(link));
        }
    }
    int sub=0;
    std::fprintf(stderr,"[nano] %d GPU experts/layer, %.3f GiB host experts, context %d\n",
                 opt.slots,28.*(Experts-opt.slots)*ExpertBytes/GiB,opt.context);
    for(int d=0;d<opt.devices;++d) {
        auto& stage=*stages.emplace_back(std::make_unique<Stage>(d,opt.context));
        auto& a=stage.arena;
        if(d==0) embedding=source.matrix(a,"tok_embeddings.weight",Vocab,D);
        for(int i=cuts[d];i<cuts[d+1];++i) {
            require(Pattern[sub]=='M' || Pattern[sub]=='*',"bad layer boundary");
            std::fprintf(stderr,"[nano] GPU %d loading block %d/%d, sublayer %d\n",d,i+1,Layers,sub);
            stage.layers.emplace_back().load(source,a,i,sub,opt,freq[i]);
            ++sub;
            if(Pattern[sub]=='E' || Pattern[sub]=='-') ++sub;
        }
        if(d+1==opt.devices) {
            final_read=source.wide(a,"wide_residual_readout","norm");
            head=source.matrix(a,"output.weight",Vocab,D);
            device_logits=a.reserve<float>(Vocab);
        }
        NANO_CU(cudaDeviceSynchronize());
        size_t available=0,total=0;
        NANO_CU(cudaMemGetInfo(&available,&total));
        std::fprintf(stderr,"[nano] GPU %d blocks %d..%d allocated %.3f GiB, free %.3f GiB\n",
                     d,cuts[d],cuts[d+1]-1,a.used/GiB,available/GiB);
    }
    require(sub==72,"incomplete model");
    if(opt.vision_device>=0) {
        vision=std::make_unique<VisionEncoder>(source,opt.vision_device);
        size_t free=0,total=0;
        NANO_CU(cudaMemGetInfo(&free,&total));
        std::fprintf(stderr,"[nano] Pixtral on GPU %d: %.3f GiB weights, %.3f GiB free\n",
                     vision->device(),vision->bytes()/GiB,free/GiB);
    }
    reset();
    auto sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-started).count();
    std::fprintf(stderr,"[nano] loaded 40 blocks in %.2f s\n",sec);
}

void Model::reset(const std::vector<Image>& images) {
    pos=0;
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
const std::vector<float>& Model::process(const int* tokens, int n, bool need_logits) {
    require(n==1 || n==2 || n==4 || n==8,"invalid chunk size");
    for(int i=0;i<n;++i) require(tokens[i]>=0 && tokens[i]<Vocab,"invalid token");
    require(pos+n<=opt.context,"context exhausted");
    ++epoch;
    for(int d=0;d<opt.devices;++d) {
        auto& stage=*stages[d];
        NANO_CU(cudaSetDevice(d));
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
            if(!link.wait_device(d,epoch,s)) throw std::runtime_error(link.last_error());
            NANO_CU(cudaMemcpy2DAsync(t->residual,sizeof(Scratch),link.recv_buffer(d,epoch),bytes,
                                      bytes,n,cudaMemcpyDeviceToDevice,s));
            if(!link.release(d,epoch,s)) throw std::runtime_error(link.last_error());
        }
        for(auto& l:stage.layers) stage.forward(l,pool,pos,n);
        NANO_CU(cudaGetLastError());
        if(d+1<opt.devices) {
            if(n>1) NANO_CU(cudaMemcpy2DAsync(stage.outgoing,bytes,t->residual,sizeof(Scratch),
                                             bytes,n,cudaMemcpyDeviceToDevice,s));
            if(!links[d]->post(d,n>1 ? stage.outgoing : t->residual,n*bytes,epoch,s))
                throw std::runtime_error(links[d]->last_error());
        } else if(need_logits) {
            t+=n-1;
            gpu::read(final_read,t->residual,t->normalized,s);
            gpu::gemv(head,Vocab,D,t->normalized,device_logits,s);
            NANO_CU(cudaMemcpyAsync(logits.data(),device_logits,Vocab*sizeof(float),cudaMemcpyDeviceToHost,s));
            NANO_CU(cudaStreamSynchronize(s));
        }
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
