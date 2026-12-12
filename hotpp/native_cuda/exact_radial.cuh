#pragma once

#include "abi.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

// Host descriptors. Tensor pointers reference frozen, contiguous FP32 CUDA
// allocations. Keep field order synchronized with exact_radial.py.
struct ExactAffine {
    int k, n, activation;  // 0=last affine, 1=SiLU, 2=tanh, 3=ReLU
    const float *w, *bias;
};
struct ExactRadial {
    int basis, depth;
    const float* frequencies;
    ExactAffine layers[32];
    const float* mixing;  // [3*C, layers[depth-1].n]
};

namespace hotpp_exact {

struct Layout { size_t second, bytes; };

inline Layout layout(const ExactRadial& m, int edges, int c) {
    if (edges < 0 || edges > INT32_MAX/2 || (c!=16 && c!=32 && c!=64 && c!=128)
        || m.depth < 1 || m.depth > 32 || m.basis < 1 || m.basis > 65536)
        throw std::invalid_argument("Invalid exact radial dimensions");
    // Alternate the [2*edges,width] primal/tangent matrices. The last MLP
    // result is always in pool 1. Reuse pool 0 for the final [2,E,3,C].
    int widths[2] = {3*c,0};
    auto record = [&](int slot,int cols) { widths[slot]=std::max(widths[slot],cols); };
    record((m.depth+1)&1,m.basis);
    int k=m.basis;
    for (int j=0;j<m.depth;++j) {
        const auto& l=m.layers[j];
        if (l.k!=k || l.n<1 || l.n>65536 ||
            (j+1==m.depth ? l.activation!=0 : l.activation<1 || l.activation>3))
            throw std::invalid_argument("Bad exact radial MLP");
        record((m.depth-j)&1,l.n);
        k=l.n;
    }
    auto bytes = [&](size_t cols) {
        constexpr size_t limit=std::numeric_limits<size_t>::max();
        if (size_t(edges) > (limit-255)/(2*cols*sizeof(float)))
            throw std::overflow_error("Radial matrix byte count overflow");
        return (size_t(edges)*2*cols*sizeof(float)+255)&~size_t(255);
    };
    size_t a=bytes(widths[0]), b=bytes(widths[1]);
    if (b>std::numeric_limits<size_t>::max()-a)
        throw std::overflow_error("Radial workspace byte count overflow");
    return {a,a+b};
}

// The original BesselPoly uses sin(w*d)/w on the isolated d==0 branch.
// At positive distances use the sinc derivative. Its Taylor expansion near
// zero avoids catastrophic cancellation in cos(x)-sin(x)/x.
__host__ __device__ inline float2 bessel(float d, float w) {
    if (d==0.f) return make_float2(0.f,1.f);
    const float x=d*w;
    float sn,cs;
    sincosf(x,&sn,&cs);
    const float value=x==0.f ? 1.f : sn/x;
    float slope;
    if (fabsf(x)<.125f) {
        const float x2=x*x;
        slope=w*x*((((1.f/45360.f)*x2-1.f/840.f)*x2+1.f/30.f)*x2-1.f/3.f);
    } else {
        slope=(cs-value)/d;
    }
    return make_float2(value,slope);
}

__host__ __device__ inline float2 envelope(const Radial& r, float d) {
    if (!(d>=0.f && d<r.cutoff)) return make_float2(0.f,0.f);
    if (r.power) {
        const float u=d/r.cutoff, s=1.f-u;
        // The polynomial has a triple zero at the cutoff. Evaluate it in
        // factored form to keep both values and derivatives well conditioned.
        float poly=0.f, up=1.f;
        for (int k=r.power;k>0;--k) {
            poly=poly*u+.5f*k*(k+1);
            if (k>1) up*=u;
        }
        const int p=r.power;
        return make_float2(s*s*s*poly,(-.5f*p*(p+1)*(p+2)/r.cutoff)*up*s*s);
    }
    const float omega=3.14159265358979323846f/(r.cutoff-r.start);
    float sn,cs;
    sincosf(fmaxf(d-r.start,0.f)*omega,&sn,&cs);
    return make_float2(.5f*(cs+1.f),-.5f*omega*sn);
}

__host__ __device__ inline float2 nonlinear(int which, float x, float dx) {
    if (which==1) {
        const float s=1.f/(1.f+expf(-x));
        return make_float2(x*s,dx*(s*(1.f+x*(1.f-s))));
    }
    if (which==2) {
        const float t=tanhf(x);
        return make_float2(t,dx*(1.f-t*t));
    }
    return x>0.f ? make_float2(x,dx) : make_float2(0.f,0.f);
}

#ifdef __CUDACC__
static __global__ void basis_kernel(Geometry g, float cutoff, const float* freq, int k, float* dst) {
    const size_t count=size_t(g.e)*k;
    for (size_t t=size_t(blockIdx.x)*blockDim.x+threadIdx.x; t<count;
         t+=size_t(gridDim.x)*blockDim.x) {
        const int e=int(t/k);
        float2 out=make_float2(0.f,0.f);
        // Padding has no initialized displacement. Test its sentinel first.
        if (g.i[e]>=0) {
            float d=g.du[e].w;
            if (d>=0.f && d<cutoff) out=bessel(d,freq[t%k]);
        }
        dst[t]=out.x;
        dst[t+count]=out.y;
    }
}

static __global__ void post_affine(Geometry g, Radial r, ExactAffine layer, float* values) {
    const size_t count=size_t(g.e)*layer.n;
    for (size_t t=size_t(blockIdx.x)*blockDim.x+threadIdx.x; t<count;
         t+=size_t(gridDim.x)*blockDim.x) {
        // Bias belongs only to the value, never to the directional derivative.
        float x=values[t]+(layer.bias ? layer.bias[t%layer.n] : 0.f);
        float dx=values[t+count];
        float2 out;
        if (layer.activation) {
            out=nonlinear(layer.activation,x,dx);
        } else {
            const int e=int(t/layer.n);
            out=make_float2(0.f,0.f);
            if (g.i[e]>=0) {
                float d=g.du[e].w;
                if (d>=0.f && d<r.cutoff) {
                    const float2 w=envelope(r,d);
                    out=make_float2(x*w.x,dx*w.x+x*w.y);
                }
            }
        }
        values[t]=out.x;
        values[t+count]=out.y;
    }
}

inline int blocks(int edges,int width) {
    return int(std::min<size_t>(65535,(size_t(edges)*width+255)/256));
}
#endif
} // namespace hotpp_exact

inline size_t exact_workspace(const ExactRadial& m, int edges, int c) {
    return hotpp_exact::layout(m,edges,c).bytes;
}

#ifdef __CUDACC__
// The caller can reuse this workspace after the corresponding message call.
// The first 6*E*C floats always contain [value/derivative,edge,rank,channel].
inline void exact_compute(const Geometry& g, const Radial& cutoff, const ExactRadial& m,
                          void* scratch, cublasHandle_t handle, cudaStream_t stream) {
    using namespace hotpp_exact;
    const auto plan=layout(m,g.e,g.c);
    if (g.e==0) return;
    if (!scratch || !g.i || !g.du || !handle || !m.frequencies || !m.mixing ||
        cutoff.power<0 || cutoff.power>16 || !std::isfinite(cutoff.cutoff) ||
        !(0.f<=cutoff.start && cutoff.start<cutoff.cutoff) || (cutoff.power && cutoff.start!=0.f))
        throw std::invalid_argument("Invalid exact radial buffers or cutoff");
    float* pool[] = {static_cast<float*>(scratch),
                     reinterpret_cast<float*>(static_cast<char*>(scratch)+plan.second)};
    int slot=(m.depth+1)&1;
    basis_kernel<<<blocks(g.e,m.basis),256,0,stream>>>(
        g,cutoff.cutoff,m.frequencies,m.basis,pool[slot]);
    for (int j=0;j<m.depth;++j) {
        const auto& l=m.layers[j];
        const Linear w{l.k,l.n,l.w,nullptr,nullptr,nullptr,nullptr};
        linear(handle,stream,w,2*g.e,pool[slot],pool[1-slot],false);
        slot=1-slot;
        post_affine<<<blocks(g.e,l.n),256,0,stream>>>(g,cutoff,l,pool[slot]);
    }
    const Linear mix{m.layers[m.depth-1].n,3*g.c,m.mixing,nullptr,nullptr,nullptr,nullptr};
    linear(handle,stream,mix,2*g.e,pool[1],pool[0],false);
    const auto status=cudaPeekAtLastError();
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
#endif
