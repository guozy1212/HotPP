#pragma once
#include "abi.h"
#include <cstdint>

// Inference-only ABI. Descriptors live on the host; all tensor pointers point
// at contiguous device storage. The owner keeps buffers alive through replay.
struct Pair { Linear forward, reverse; };
struct Layer {
    Radial radial;
    Pair channel[3], projection[3];
    const float *gate_weight[3], *gate_bias[3];
};
struct Potential {
    int width, count, elements;
    float mean, stddev;
    const float *embedding, *ground;
    const Layer *layers;
    Pair readout;
    const float *last;
    float bias;
};
struct Frame {
    const int64_t *species, *src, *dst;
    const float *positions, *offsets, *scaling, *volume;
    double *energy;
    float *forces, *virial, *stress;
};

extern "C" {
int hotpp_abi_version();
// Optional. Query with ordinary metadata, then supply all radial tables
// as contiguous [interval,rank,channel,4] arrays to hotpp_prepare_float4.
int hotpp_accepts_float4(const Potential*);
const char *hotpp_prepare_float4(const Potential*, const Frame*, int n, int capacity,
                                cudaStream_t, void **instance, size_t *bytes);
const char *hotpp_prepare(const Potential*, const Frame*, int n, int capacity,
                          cudaStream_t, void **instance, size_t *bytes);
const char *hotpp_replay(void *instance, cudaStream_t);
cudaGraphExec_t hotpp_executable(void *instance);
void hotpp_destroy(void *instance);
}
