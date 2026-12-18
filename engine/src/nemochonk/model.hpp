#pragma once

#include "experts.hpp"
#include "parallel.hpp"
#include "vision.hpp"
#include "strata/mgpu/transport.hpp"
#include <memory>
#include <map>
#include <csignal>
#include <vector>

namespace strata::nano {

struct Options {
    std::string model, profile;
    int context=8192, slots=224, threads=10, devices=4;
    int vision_device=-1;
    bool host_staged=false, parallel_dense=false;
    bool peer_experts=false, elastic_experts=false;
    bool pipeline=false;
    bool wide=false;
};

struct Layer {
    int block=0;
    bool linear=false;
    Wide attention{}, shortcut{}, ffn{};
    GDP g{};
    BF* kv=nullptr;
    const BF *wq=nullptr, *wk=nullptr, *wv=nullptr, *wo=nullptr;
    const BF *gate_g=nullptr, *decay=nullptr, *beta=nullptr;
    const BF *iq=nullptr, *ik=nullptr, *iw=nullptr, *inq=nullptr, *ibq=nullptr, *ink=nullptr, *ibk=nullptr;
    const BF *w1=nullptr, *w2=nullptr, *gate=nullptr, *down=nullptr, *up=nullptr, *norm=nullptr;
    std::unique_ptr<ExpertBank> bank;
    std::string expert_prefix;
    Rows qkvg, dense_in, dense_out;
    void load(Checkpoint& src, DeviceArena& arena, int idx, int sub, const Options& opt,
              Parallel* team);
    void reset(Stream stream) const;
};

struct Stage {
    explicit Stage(int device, int context, int capacity=MaxChunk);
    Stage(const Stage&)=delete;
    ~Stage();
    void forward(Layer& layer, HostPool& pool, int pos, int n, bool piped=false);
    DeviceArena arena;
    Stream stream{};
    cudaEvent_t routed{};
    Scratch* t=nullptr;
    float* outgoing=nullptr;
    AttentionWork work{};
    Routing* host=nullptr;
    float* partial=nullptr;
    Slice* weights=nullptr;
    std::vector<Layer> layers;
    std::unique_ptr<Parallel> team;
    bool peer_experts=false;
    bool tracing=false;
    cudaEvent_t head_end{};
    std::array<std::array<cudaEvent_t,7>,Layers> events{};
    void mark(int layer,int point);
};

struct Counts {
    uint64_t hot=0, total=0;
};

class Model {
public:
    explicit Model(const Options& options);
    void reset(const std::vector<Image>& images={});
    int begin_prompt(const std::vector<int>& tokens, const std::vector<Image>& images,
                     bool enabled, const std::string& key);
    void checkpoint();
    void complete(const std::vector<int>& generated);
    void clear_prefix();
    int prefill(const int* tokens,int count,const volatile std::sig_atomic_t& cancel);
    // No unembedding for intermediate prompt tokens.
    const std::vector<float>& process(const int* tokens, int n, bool need_logits, int* greedy_id=nullptr);
    void save_profile() const;
    Counts counts() const;
    int capacity() const {return opt.context;}
private:
    void input(int d,const int* tokens,int n,uint64_t seq);
    void send(int d,int n,uint64_t seq);
    Options opt;
    HostPool pool;
    std::vector<std::unique_ptr<Stage>> stages;
    std::vector<std::unique_ptr<mgpu::Transport>> links;
    std::unique_ptr<VisionEncoder> vision;
    std::unique_ptr<DeviceArena> image_arena;
    float* visual_features=nullptr;
    int visual_count=0, visual_cursor=0;
    uint64_t epoch=0;
    int pos=0;
    const BF *embedding=nullptr, *head=nullptr;
    Wide final_read{};
    float* device_logits=nullptr;
    int* best=nullptr;
    Rows split_head;
    bool timing=false;
    int dirty_end=0;
    // KV rows stay on device. Only recurrent state and convolution history
    // need copies to roll back to an earlier shared prefix.
    using State = std::array<std::vector<float>,4>;
    std::map<int,State> snapshots;
    std::vector<int> prefix;
    std::string prefix_key;
    bool caching=false;
    void transfer_state(int device, State& snapshot, bool save);
    void trim_prefix();
    void mark_kv_write(int end) {
        if(opt.wide && end>WarmLimit && end>dirty_end) dirty_end=end;
    }
    int samples=0;
    double timing_ms[8]{};
    std::vector<float> logits;
};

int self_test();
} // namespace strata::nano
