#pragma once

#include "checkpoint.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include <memory>

namespace strata::nano {
using Popularity=std::array<uint64_t,Experts>;

struct Dispatch {
    Hot gpu{};
    Slice cpu{};
};

class ExpertBank {
public:
    void load(Checkpoint& source, DeviceArena& arena, const std::string& prefix,
              int slots, const Popularity& history);
    Dispatch select(const float* logits);
    const Byte* host_matrix(int slot, int projection) const {
        return host.get()+size_t(slot)*ExpertBytes+projection*MatrixBytes;
    }
    Popularity counts{};
    uint64_t hits=0;
private:
    Byte* device=nullptr;
    std::unique_ptr<Byte[]> host;
    std::array<int,Experts> placement{};
    std::array<float,Experts> bias{};
};

class HostPool {
public:
    explicit HostPool(int nthreads);
    void run(const ExpertBank& layer, const Slice& cpu, const float* x, float* partial);
private:
    int threads;
    quant::DotFn dot;
    quant::ActQuantFn quantize;
    alignas(64) float hidden[Top][FF];
    alignas(64) float output[Top][Latent];
    alignas(64) Byte qx[Latent/32*34], qhidden[Top][FF/32*34];
};

// Checkpoint layout: two adjacent E2M1 values per byte and separate scales.
// Strata layout: E8M0, then bytes holding positions j (low) and j+16 (high).
void repack_matrix(const Byte* src, Byte* dst);
Dispatch route(const float* logits, const float* bias, const int* slots,
               Popularity& counts, const Byte* base);
} // namespace strata::nano
