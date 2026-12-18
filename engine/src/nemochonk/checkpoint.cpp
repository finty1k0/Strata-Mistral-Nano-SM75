#include "checkpoint.hpp"
#include "../image/vae/safetensors_lite.hpp"
#include "../mgpu/json_lite.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <filesystem>
#include <iterator>
#include <limits>

namespace strata::nano {
namespace {
using mgpu::json::Value;
Value read_config(const std::string& path) {
    std::ifstream in(path);
    require(bool(in), "cannot open "+path);
    std::string text((std::istreambuf_iterator<char>(in)), {}), error;
    Value value;
    if (!mgpu::json::Parser(text).parse(value,error)) throw std::runtime_error(path+": "+error);
    return value;
}
void validate_params(const Value& p) {
    const auto* g = p.get("gdp");
    const auto* m = p.get("moe");
    const auto* d = p.get("dsa");
    const auto* r = p.get("residual");
    const auto* wr = r ? r->get("wide_residual") : nullptr;
    const auto* retain = wr ? wr->get("retention") : nullptr;
    const auto* c = p.get("converted");
    const auto* vi = p.get("vision_encoder");
    require(vi && vi->num_or("hidden_size",0)==2048 && vi->num_or("num_hidden_layers",0)==30 &&
            vi->num_or("num_attention_heads",0)==16 && vi->num_or("intermediate_size",0)==6144 &&
            vi->num_or("image_token_id",0)==10 && vi->num_or("image_break_token_id",0)==12 &&
            vi->num_or("image_end_token_id",0)==13 && vi->num_or("patch_size",0)==14 &&
            vi->num_or("spatial_merge_size",0)==2 && vi->num_or("max_image_size",0)==1540 &&
            vi->num_or("rope_theta",0)==10000 && vi->bool_or("projector_gelu_tanh_approximate",false) &&
            vi->bool_or("add_pre_mm_projector_layer_norm",false) && !vi->bool_or("adapter_bias",true),
            "unsupported Nano vision configuration");
    require(p.str_or("hybrid_layer_pattern","")==Pattern && p.num_or("dim",0)==D &&
            p.num_or("n_layers",0)==72 && p.num_or("vocab_size",0)==Vocab &&
            p.num_or("n_heads",0)==MQHeads && p.num_or("n_kv_heads",0)==1 &&
            p.num_or("head_dim",0)==MQDim && p.str_or("nope","")=="nope" &&
            p.str_or("ffn_type","")=="squared_relu" && p.num_or("squared_relu_tanh_clamp_scale",0)==16 &&
            p.num_or("norm_eps",0)==1e-5 && p.num_or("hidden_dim",0)==12288 &&
            g && g->num_or("num_householder",0)==Steps && g->num_or("n_qk_heads",0)==Heads &&
            g->num_or("n_v_heads",0)==Heads && g->num_or("qk_head_dim",0)==K &&
            g->num_or("v_head_dim",0)==V && g->num_or("conv_kernel_size",0)==4 &&
            g->str_or("output_gate","")=="mamba2" &&
            m && m->num_or("num_experts",0)==Experts && m->num_or("num_experts_per_tok",0)==Top &&
            m->num_or("num_shared_experts",0)==1 && m->num_or("expert_hidden_dim",0)==FF &&
            m->num_or("expert_latent_dim",0)==Latent && m->num_or("routed_scale",0)==3.16 &&
            m->str_or("renorm_strategy","")=="NORMALIZED_SIGMOID" &&
            m->str_or("router_bias_space","")=="score" && m->bool_or("shortcut_moe_pos1",false) &&
            m->bool_or("expert_latent_rms_norm",false) &&
            d && d->num_or("topk",0)==SparseK && d->num_or("head_dim",0)==IndexDim &&
            d->num_or("n_heads",0)==IndexHeads && d->num_or("norm_eps",0)==1e-6 &&
            wr && wr->num_or("num_residuals",0)==3 && retain && retain->num_or("max_forget",0)==0.1 &&
            c && c->bool_or("PackMxfp4RoutedExperts",false),
            "expected original Mistral 5 Nano Preview 95B-A7B MXFP4 consolidated weights");
}
float sigmoid(float x) { return 1.f/(1.f+std::exp(-x)); }
} // namespace

DeviceArena::~DeviceArena() {
    cudaSetDevice(device);
    for (void* p : allocations) cudaFree(p);
}

Checkpoint::Checkpoint(const std::string& dir) : staging(16u<<20) {
    static_assert(std::endian::native==std::endian::little);
    validate_params(read_config(dir+"/params.json"));
    // The data offsets in the four safetensors headers are authoritative. Check
    // them against both the actual file sizes and the published index.
    auto index=read_config(dir+"/consolidated.safetensors.index.json");
    const auto* map=index.get("weight_map");
    const auto* meta=index.get("metadata");
    require(map && meta && map->o.size()==60861,"incorrect Nano shard index");
    uint64_t total=0;
    std::array<std::string,4> shards;
    for(int i=0;i<4;++i) {
        shards[i]="consolidated-0000"+std::to_string(i+1)+"-of-00004.safetensors";
        std::string file=dir+"/"+shards[i];
        image::StFile st;
        std::string error=image::st_read_header(file,st);
        require(error.empty(),error);
        uint64_t length=std::filesystem::file_size(file);
        require(length>=st.data_start,"invalid data section: "+file);
        std::vector<std::pair<uint64_t,uint64_t>> ranges;
        for(const auto& [name,t] : st.tensors) {
            require(t.begin<=t.end && t.end<=length-st.data_start,"truncated shard at "+name);
            Entry e{i,st.data_start+t.begin,t.end-t.begin,t.shape,t.dtype};
            require(names.emplace(name,e).second,"duplicate tensor "+name);
            ranges.emplace_back(t.begin,t.end);
        }
        std::sort(ranges.begin(),ranges.end());
        uint64_t end=0;
        for(const auto& r:ranges) {
            require(r.first==end,"non-contiguous tensor data: "+file);
            end=r.second;
        }
        require(st.data_start+end==length,"wrong file size: "+file);
        total+=end;
        files[i].open(file,std::ios::binary);
        require(files[i].good(),"cannot open "+file);
    }
    require(total==63283851710ull && total==meta->num_or("total_size",0)
            && names.size()==map->o.size(),"Nano checkpoint size mismatch");
    for(const auto& [k,v]:map->o) {
        auto it=names.find(k);
        require(it!=names.end() && v.s==shards[it->second.shard],"index mismatch: "+k);
    }
}

const Checkpoint::Entry& Checkpoint::tensor(const std::string& key, const std::string& type,
                                             const std::vector<int64_t>& dims) {
    auto it=names.find(key);
    require(it!=names.end(),"missing tensor "+key);
    const auto& e=it->second;
    uint64_t bytes=type=="U8"?1:type=="BF16"?2:4;
    for(auto d:dims) bytes*=d;
    require(e.dtype==type && e.dims==dims && e.size==bytes,"unexpected shape or dtype: "+key);
    return e;
}

void Checkpoint::copy(const Entry& e, void* dst, bool gpu) {
    auto& in=files[e.shard];
    in.seekg(e.offset);
    Byte* out=static_cast<Byte*>(dst);
    for(uint64_t off=0;off<e.size;) {
        size_t n=std::min<uint64_t>(staging.size(),e.size-off);
        auto* p=gpu ? staging.data() : out+off;
        in.read(reinterpret_cast<char*>(p),n);
        require(in.good(),"read failed in shard "+std::to_string(e.shard+1));
        if(gpu) NANO_CU(cudaMemcpy(out+off,p,n,cudaMemcpyHostToDevice));
        off+=n;
    }
}

const BF* Checkpoint::matrix(DeviceArena& a, const std::string& key, int rows, int cols) {
    std::vector<int64_t> dims{rows};
    if(cols) dims.push_back(cols);
    return tensor_bf16(a,key,dims);
}
BF* Checkpoint::tensor_bf16(DeviceArena& a, const std::string& key, const std::vector<int64_t>& dims) {
    const auto& e=tensor(key,"BF16",dims);
    BF* out=a.reserve<BF>(e.size/2);
    copy(e,out,true);
    return out;
}
void Checkpoint::read_rows(const std::string& key,int rows,int cols,int first,int count,BF* dst) {
    auto e=tensor(key,"BF16",{rows,cols});
    require(first>=0 && count>0 && first<=rows-count,"bad row range for "+key);
    e.offset+=size_t(first)*cols*sizeof(BF);
    e.size=size_t(count)*cols*sizeof(BF);
    copy(e,dst,true);
}
void Checkpoint::host_float(const std::string& key, float* values, int n) {
    copy(tensor(key,"F32",{n}),values,false);
}
void Checkpoint::expert(const std::string& prefix, int index, Byte* data) {
    const auto base=prefix+"experts."+std::to_string(index)+".";
    for(int i=0;i<2;++i) {
        int rows=i ? Latent : FF, cols=i ? FF : Latent;
        auto key=base+(i ? "w2." : "w1.");
        Byte* dst=data+i*MatrixBytes;
        copy(tensor(key+"weight","U8",{rows,cols/2}),dst,false);
        copy(tensor(key+"weight_scale","U8",{rows,cols/32}),dst+Groups*16,false);
        require(std::find(dst+Groups*16,dst+MatrixBytes,Byte(255))==dst+MatrixBytes,
                "NaN scale in "+key);
    }
}
Wide Checkpoint::wide(DeviceArena& a, const std::string& reader, const std::string& norm,
                      const std::string& writer) {
    Wide w{};
    auto load=[&](const std::string& key,float* dst) {
        BF bits[3];
        copy(tensor(key,"BF16",{3}),bits,false);
        for(int i=0;i<3;++i) dst[i]=std::bit_cast<float>(unsigned(bits[i])<<16);
    };
    load(reader+".read_logit",w.read);
    if (!writer.empty()) {
        load(writer+".write_logit",w.write);
        load(writer+".discount.retention_logit",w.retain);
    }
    for(int i=0;i<3;++i) {
        w.read[i]=sigmoid(w.read[i]);
        w.write[i]=2.f*sigmoid(w.write[i]);
        w.retain[i]=1.f-0.1f*sigmoid(-w.retain[i]);
    }
    w.norm=matrix(a,norm+".weight",D);
    return w;
}
} // namespace strata::nano
