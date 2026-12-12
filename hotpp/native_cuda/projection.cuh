#pragma once
#include "engine.h"
#include <stdexcept>
#include <type_traits>

// Forward body projection. For [C,4*C] weights the resident transpose
// gives coalesced loads across output channels. The same thread reduces
// all tensor components, so a separate gate kernel never reads z back.
namespace projection {
constexpr int C=64, K=256, BK=16;

__device__ __forceinline__ void async_copy(float4* dst,const float4* src) {
#if __CUDA_ARCH__ >= 800
    unsigned address=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
#else
    *dst=*src;
#endif
}

template<int P,int Atoms>
struct Tile {
    // Padding shifts the bank chosen by each successive component.
    float4 a[Atoms*P][BK/4+1], b[BK][C/4];

    __device__ __forceinline__ void load(int live,int k,const float4* x,const float4* wt) {
        constexpr int threads=Atoms*(C/4);
        #pragma unroll
        for (int i=0; i<Atoms*P*(BK/4); i+=threads) {
            int pos=i+threadIdx.x;
            if (pos<Atoms*P*(BK/4)) {
                int row=pos/(BK/4), col=pos%(BK/4);
                async_copy(&a[row][col],x+min(row,live*P-1)*(K/4)+k/4+col);
            }
        }
        #pragma unroll
        for (int i=0; i<BK*(C/4); i+=threads) {
            int pos=i+threadIdx.x;
            if (pos<BK*(C/4))
                async_copy(&b[pos/(C/4)][pos%(C/4)],wt+k*(C/4)+pos);
        }
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;" ::: "memory");
#endif
    }
};

__device__ __forceinline__ void fma4(float4& acc,float a,float4 b) {
    acc.x=__fmaf_rn(a,b.x,acc.x); acc.y=__fmaf_rn(a,b.y,acc.y);
    acc.z=__fmaf_rn(a,b.z,acc.z); acc.w=__fmaf_rn(a,b.w,acc.w);
}

// One thread owns four channels of a complete vector or 3x3 tensor.
// The channel dot products and the norm both use their original FP32 inputs.
// The unactivated z remains available to the original backward routine.
template<int P,int Atoms>
__global__ void project_gate(int n,const float4* __restrict__ x,const float4* __restrict__ wt,
                             const float4* bias,const float4* weight,const float4* offset,
                             float4* __restrict__ z,float4* __restrict__ state) {
    __shared__ Tile<P,Atoms> tiles[2];
    const int first=blockIdx.x*Atoms, live=min(n-first,Atoms);
    const int atom=threadIdx.x/(C/4), col=threadIdx.x%(C/4);
    const float4* input=x+first*P*(K/4);
    float4 acc[P]={};
    tiles[0].load(live,0,input,wt);
    #pragma unroll 1
    for (int k=0;k<K;k+=BK) {
        const int slot=(k/BK)&1;
#if __CUDA_ARCH__ >= 800
        asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        // Also protects reuse of the previous bank by the next transfer.
        __syncthreads();
        if (k+BK<K) tiles[1-slot].load(live,k+BK,input,wt);
        #pragma unroll
        for (int j=0;j<BK/4;++j) {
            float4 b0=tiles[slot].b[4*j][col], b1=tiles[slot].b[4*j+1][col];
            float4 b2=tiles[slot].b[4*j+2][col], b3=tiles[slot].b[4*j+3][col];
            #pragma unroll
            for (int p=0;p<P;++p) {
                float4 a=tiles[slot].a[atom*P+p][j];
                fma4(acc[p],a.x,b0); fma4(acc[p],a.y,b1);
                fma4(acc[p],a.z,b2); fma4(acc[p],a.w,b3);
            }
        }
    }
    if (atom>=live) return;
    const int base=(first+atom)*P*(C/4)+col;
    const float4 b=bias ? bias[col] : make_float4(0.f,0.f,0.f,0.f);
    float4 norm={};
    #pragma unroll
    for (int p=0;p<P;++p) {
        auto& v=acc[p];
        v.x+=b.x; v.y+=b.y; v.z+=b.z; v.w+=b.w;
        if (z) z[base+p*(C/4)]=v;
        norm.x+=v.x*v.x; norm.y+=v.y*v.y; norm.z+=v.z*v.z; norm.w+=v.w*v.w;
    }
    const float4 w=weight[col], s=offset[col];
    float4 gate=make_float4(1.f/(1.f+expf(-(norm.x*w.x+s.x))),
                            1.f/(1.f+expf(-(norm.y*w.y+s.y))),
                            1.f/(1.f+expf(-(norm.z*w.z+s.z))),
                            1.f/(1.f+expf(-(norm.w*w.w+s.w))));
    #pragma unroll
    for (int p=0;p<P;++p) {
        int i=base+p*(C/4);
        const float4 v=acc[p], a=state[i];
        state[i]=make_float4(v.x*gate.x+a.x,v.y*gate.y+a.y,v.z*gate.z+a.z,v.w*gate.w+a.w);
    }
}

inline bool apply(const Layer& layer,int q,int n,const float* x,
                  float* z,float* state,cudaStream_t stream) {
    if (!q) return false;
    const Pair& m=layer.projection[q];
    const float* w=layer.gate_weight[q];
    const float* b=layer.gate_bias[q];
    if (m.forward.hi || m.forward.k!=K || m.forward.n!=C || m.reverse.n!=K ||
        m.reverse.k!=C || !m.reverse.w || !w || !b || !state || !x ||
        ((uintptr_t(x)|uintptr_t(z)|uintptr_t(state)|uintptr_t(m.reverse.w)|
          uintptr_t(m.forward.bias)|uintptr_t(w)|uintptr_t(b))&15u)) return false;
    auto launch=[&](auto components,auto rows) {
        constexpr int P=decltype(components)::value, Atoms=decltype(rows)::value;
        project_gate<P,Atoms><<<(n-1)/Atoms+1,Atoms*C/4,0,stream>>>(
            n,reinterpret_cast<const float4*>(x),reinterpret_cast<const float4*>(m.reverse.w),
            reinterpret_cast<const float4*>(m.forward.bias),reinterpret_cast<const float4*>(w),
            reinterpret_cast<const float4*>(b),reinterpret_cast<float4*>(z),reinterpret_cast<float4*>(state));
    };
    using p3=std::integral_constant<int,3>;
    using p9=std::integral_constant<int,9>;
    using a8=std::integral_constant<int,8>;
    using a16=std::integral_constant<int,16>;
    if (q==2) launch(p9{},a8{});
    else launch(p3{},a16{});
    return true;
}
}  // namespace projection
