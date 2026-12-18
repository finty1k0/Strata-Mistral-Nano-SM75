#pragma once
#include "checkpoint.hpp"
#include <memory>
namespace strata::nano {
constexpr int Large = 256;
constexpr int WarmLimit = 32768;
constexpr size_t Pitch = sizeof(Scratch)/sizeof(float);
constexpr int Jobs = Large*Top;

struct Group {
    const Byte* matrix;
    int ids[8];
};
struct WorkList {
    Group groups[Jobs];
    int order[Jobs];
    Slice reduce[Large];
};
struct Plan {
    int groups=0, jobs=0;
    WorkList* list=nullptr;
};
struct TensorBlock {
    struct Impl;
    std::unique_ptr<Impl> p;
    TensorBlock(DeviceArena& arena,int max_rows,int max_cols);
    ~TensorBlock();
    static void pack(BF* weights,size_t elements);
    void run(const BF* w,int rows,int cols,const float* x,float* y,int n,Stream s,bool packed=false);
};
struct Grouped {
    struct Impl;
    std::unique_ptr<Impl> p;
    explicit Grouped(DeviceArena& arena);
    ~Grouped();
    WorkList* host();
    void run(Scratch* t,Plan plan,int n,Stream s);
};
void wide_merge(Scratch* t,const BF* norm,int n,const Slice* device,Stream s);
} // namespace
