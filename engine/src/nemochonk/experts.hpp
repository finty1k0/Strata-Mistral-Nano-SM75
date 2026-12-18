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
    Dispatch select_wide(const float* logits);
    const Byte* matrix(int slot) const {
        return slot<resident ? device+size_t(slot)*ExpertBytes : overlay+size_t(slot-resident)*ExpertBytes;
    }
    void extend(Byte* storage,int count,int offset);
    int restore(int dirty_slots, int protected_slots=0);
    const Byte* host_matrix(int slot, int projection) const {
        return host.get()+size_t(slot)*ExpertBytes+projection*MatrixBytes;
    }
    Popularity counts{};
    uint64_t hits=0;
private:
    Byte* device=nullptr;
    std::unique_ptr<Byte[]> host;
    std::array<int,Experts> placement{};
    std::array<int,Experts> extended{};
    int resident=0, extra=0, first_slot=0;
    Byte* overlay=nullptr;
    std::array<float,Experts> bias{};
};

class HostPool {
public:
    explicit HostPool(int nthreads);
    void run(const ExpertBank& layer, const Slice& cpu, const float* x, float* partial);
    void batch(const ExpertBank& layer,const Dispatch* jobs,const Routing* inputs,
               float* partial,int n) const;
private:
    int threads;
    quant::ActQuantFn quantize;
    alignas(64) float output[Top][Latent];
    alignas(64) Byte qx[Latent/32*34];
};

// Checkpoint layout: two adjacent E2M1 values per byte and separate scales.
// Strata layout: E8M0, then bytes holding positions j (low) and j+16 (high).
void repack_matrix(const Byte* src, Byte* dst);
void repack_cold(const Byte* src, Byte* dst);
bool check_cold_kernel(const Byte* raw, const float* input, int k);
Dispatch route(const float* logits, const float* bias, const int* slots,
               Popularity& counts, const Byte* base);
} // namespace strata::nano
