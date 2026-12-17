#pragma once

#include "experts.hpp"
#include "vision.hpp"
#include "strata/mgpu/transport.hpp"
#include <memory>
#include <vector>

namespace strata::nano {

struct Options {
    std::string model, profile;
    int context=8192, slots=224, threads=10, devices=4;
    int vision_device=-1;
    bool host_staged=false;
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
    void load(Checkpoint& src, DeviceArena& arena, int idx, int sub, const Options& opt,
              const Popularity& freq);
    void reset(Stream stream) const;
};

struct Stage {
    explicit Stage(int device, int context);
    Stage(const Stage&)=delete;
    ~Stage();
    void forward(Layer& layer, HostPool& pool, int pos, int n);
    DeviceArena arena;
    Stream stream{};
    cudaEvent_t routed{};
    Scratch* t=nullptr;
    float* outgoing=nullptr;
    AttentionWork work{};
    Routing* host=nullptr;
    float* partial=nullptr;
    std::vector<Layer> layers;
};

struct Counts {
    uint64_t hot=0, total=0;
};

class Model {
public:
    explicit Model(const Options& options);
    void reset(const std::vector<Image>& images={});
    // No unembedding for intermediate prompt tokens.
    const std::vector<float>& process(const int* tokens, int n, bool need_logits);
    void save_profile() const;
    Counts counts() const;
    int capacity() const {return opt.context;}
private:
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
    std::vector<float> logits;
};

int self_test();
} // namespace strata::nano
