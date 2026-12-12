#pragma once
#include "engine.h"
#include <vector>

// Host-only build state. All device buffers are slices of the graph arena.
// The caller's Linear descriptors and both source FP16 arrays stay unchanged.
class PackedMatrices {
    struct Entry {
        const void* hi;
        const void* lo;
        int k, n;
        uint4* data;
    };
    std::vector<Entry> entries;
    const Entry* find(const Linear& l) const;
public:
    void collect(const Potential& p, bool derivatives);
    template<class Arena> void layout(Arena& arena) {
        for (auto& e : entries)
            e.data=arena.template get<uint4>(size_t(e.k)*e.n/4);
    }
    bool enqueue(cudaStream_t stream) const;
    void apply(cublasHandle_t handle, cudaStream_t stream, const Linear& l, int m,
               const float* x, float* y, bool add) const;
};
