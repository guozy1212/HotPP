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

// Optional double input storage. Use positions and offsets together in
// place of the corresponding FP32 fields of Frame. Scaling stays FP32.
struct Geometry64 {
    const double *positions, *offsets;
};

// Try to consume a body activation, projection and message adjoint at once.
// On false no work has been enqueued and the caller uses the general path.
bool dense_message_backward(const Geometry&, const Radial&, const Layer&,
                            const float* const* x, const float* const* z,
                            const float* const* state, float* const* dx, cudaStream_t,
                            const float4* packed=nullptr);

extern "C" {
int hotpp_abi_version();
const char *hotpp_prepare_geometry64(const Potential*, const Frame*, int n, int capacity,
                                    cudaStream_t, void **instance, size_t *bytes,
                                    Geometry64, int float4_tables, const void *exact_radial);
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

// Body centers [first,first+count) consume the full neighbor CSR and all node
// inputs, but write compact path rows beginning at zero.
void body_tile(const Geometry&, const Radial&, int first, int count,
               const float* const* x, float* const* y, cudaStream_t);

// When possible, write the next layer's transformed features as well.
// On false nothing was enqueued and the caller uses body_tile.
bool grouped_message_forward(const Geometry&, const Radial&, const Layer&,
                             const float* const* x, float* const* z, float* const* state,
                             const Layer& after, float* const* next_x, bool end,
                             bool& prepared, cudaStream_t);
