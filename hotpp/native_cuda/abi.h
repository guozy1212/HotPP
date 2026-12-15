#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>

// Host-side descriptors, with device pointers. Every operation enqueues on stream.
struct alignas(8) RadialPoint {
    float value, slope;
};
struct Geometry {
    int n, e, c;
    int *i, *j, *ip, *io, *jp, *jo;
    float4 *du, *grad;
    RadialPoint *points;
    // Preserve the v1 descriptor layout for low-level callers. Grouped VJPs
    // now borrow jo after the terminal layer has consumed the reverse CSR.
    static constexpr int centers=8, segment_bits=10, segment=1<<segment_bits;
    int2 *ranges=nullptr, *members=nullptr;
    int *groups=nullptr;

    // A null center permutation means geometry is already in CSR order.
    __device__ __forceinline__ int edge_at(int pos) const {
        return io ? io[pos] : pos;
    }
};
struct Radial {
    const float *table;
    int origin, scale, power;
    float cutoff, start;
};
struct Linear {
    int k, n;
    const float *w, *bias;
    const void *hi, *lo;
    const float *inverse;
};
void message_forward(const Geometry& g, const Radial& r, int kind,
                     const float* const* x, float* const* y, cudaStream_t stream);
void message_backward(const Geometry& g, const Radial& r, int kind,
                      const float* const* x, const float* const* dy, float* const* dx,
                      cudaStream_t stream);
void linear(cublasHandle_t handle, cudaStream_t stream, const Linear& l, int m,
            const float* x, float* y, bool add);
void activate(cudaStream_t stream, int n, int c, int parts, const float* x,
              const float* residual, const float* weight, const float* bias,
              const float* grad, float* out);
