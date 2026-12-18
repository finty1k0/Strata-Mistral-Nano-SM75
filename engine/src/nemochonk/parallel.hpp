#pragma once
#include "checkpoint.hpp"
#include "wide.hpp"
#include <memory>

namespace strata::nano {

// Only rows are split. Each dot executes the original reduction in full on one GPU.
struct Rows {
    BF* w[4]{};
    int rows=0, cols=0;
    const BF* replica=nullptr;
};

class Parallel {
    struct Worker {
        DeviceArena arena;
        Stream stream{};
        cudaEvent_t done{};
        float *in=nullptr,*out=nullptr;
        explicit Worker(int ordinal);
        ~Worker();
    };
    DeviceArena& home;
    cudaEvent_t ready{};
    std::unique_ptr<Worker> helper[3];
    Scratch* expert_work=nullptr;
    std::unique_ptr<TensorBlock> gemm;
    std::unique_ptr<Grouped> grouped;
public:
    explicit Parallel(DeviceArena& owner);
    ~Parallel();
    Rows load(Checkpoint& cp, const std::vector<std::pair<std::string,int>>& sequence, int cols);
    void run(const Rows& p,const float* x,float* y,int batch,Stream stream);
    int expert_device() const {return helper[1]->arena.device;}
    void enable_experts();
    void enable_wide();
    TensorBlock& dense() {return *gemm;}
    WorkList* work_list() {return grouped->host();}
    void run_grouped(Plan plan,Scratch* owner,int n,Stream stream);
    void experts(const Hot& plan,Scratch* owner,Stream stream);
    void experts_batch(const HotBatch& batch,Scratch* owner,Stream stream);
    size_t remote_bytes() const;
};
} // namespace strata::nano
