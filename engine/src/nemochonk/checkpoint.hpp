#pragma once
#include "common.hpp"
#include <array>
#include <fstream>
#include <map>
#include <vector>

namespace strata::nano {

// Own all allocations on one device. No changing the current device per tensor.
struct DeviceArena {
    const int device;
    size_t used = 0;
    std::vector<void*> allocations;
    explicit DeviceArena(int ordinal) : device(ordinal) { NANO_CU(cudaSetDevice(device)); }
    DeviceArena(const DeviceArena&) = delete;
    ~DeviceArena();
    template<class T> T* reserve(size_t n) {
        if (!n) return nullptr;
        T* t=nullptr;
        NANO_CU(cudaMalloc(&t, n*sizeof(T)));
        allocations.push_back(t);
        used+=n*sizeof(T);
        return t;
    }
};

class Checkpoint {
    struct Entry {
        int shard;
        uint64_t offset, size;
        std::vector<int64_t> dims;
        std::string dtype;
    };
    std::array<std::ifstream,4> files;
    std::map<std::string, Entry> names;
    std::vector<Byte> staging;
    const Entry& tensor(const std::string& key, const std::string& type,
                        const std::vector<int64_t>& dims);
    void copy(const Entry& e, void* dst, bool gpu);
public:
    explicit Checkpoint(const std::string& dir);
    void read_rows(const std::string& key, int rows, int cols, int first, int count, BF* dst);
    BF* tensor_bf16(DeviceArena& a, const std::string& key, const std::vector<int64_t>& shape);
    const BF* matrix(DeviceArena& a, const std::string& key, int rows, int cols=0);
    void host_bf16(const std::string& key,const std::vector<int64_t>& shape,BF* dst) {
        copy(tensor(key,"BF16",shape),dst,false);
    }
    void host_float(const std::string& key, float* values, int n);
    void expert(const std::string& prefix, int index, Byte* data);
    Wide wide(DeviceArena& a, const std::string& reader, const std::string& norm,
              const std::string& writer="");
};
} // namespace strata::nano
