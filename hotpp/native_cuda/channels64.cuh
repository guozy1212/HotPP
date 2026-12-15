#pragma once
#include "projection.cuh"

// Dense 32- and 64-wide products. The companion matrix in each frozen pair already
// stores the transpose, so both orientations use coalesced [K,N] weights.
namespace channels64 {
using projection::async_copy;
using projection::fma4;
constexpr int BK=16;
using In=const float4*;
using Out=float4*;
inline In in(const float* p) { return reinterpret_cast<In>(p); }
inline Out out(float* p) { return reinterpret_cast<Out>(p); }
inline bool aligned(const void* p) { return !(uintptr_t(p)&15); }
template<int C>
inline bool ready(const Pair& p) {
    return p.forward.n==C && p.forward.k==C && p.reverse.n==C && p.reverse.k==C &&
        !p.forward.hi && !p.reverse.hi && p.forward.w && p.reverse.w &&
        aligned(p.forward.w) && aligned(p.reverse.w) &&
        aligned(p.forward.bias) && aligned(p.reverse.bias);
}

__device__ __forceinline__ void commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

// Only the Start endpoint moment is exactly symmetric in memory. Compute
// six rows there. Expand in physical order for both the norm and the tape.
__host__ __device__ constexpr int select6(int i) {
    return i<3 ? i : i<5 ? i+1 : 8;
}
__host__ __device__ constexpr int expand9(int i) {
    return i<3 ? i : i==3 ? 1 : i<=5 ? i-1 : i==6 ? 2 : i-3;
}

template<int C,int Rows>
struct Tile {
    static constexpr int V=C/4;
    float4 a[Rows][BK/4+1];
    float4 b[BK][V];

    template<int Threads>
    __device__ __forceinline__ void weights(In w,int k) {
        #pragma unroll
        for(int pos=0;pos<BK*V;pos+=Threads) {
            const int p=threadIdx.x+pos;
            async_copy(&b[p/V][p%V],w+k*V+p);
        }
    }
    template<int Threads,int R>
    __device__ __forceinline__ void load(In x,In w,int live,int k) {
        #pragma unroll
        for(int pos=0;pos<Rows*(BK/4);pos+=Threads) {
            const int p=threadIdx.x+pos;
            if(p<Rows*(BK/4)) {
                int row=min(p/(BK/4),live-1);
                if constexpr(R==6) row=(row/6)*9+select6(row%6);
                async_copy(&a[p/(BK/4)][p%(BK/4)],x+row*V+k/4+p%(BK/4));
            }
        }
        weights<Threads>(w,k);
        commit();
    }

    // Each thread accumulates four output channels for R input rows.
    template<int R>
    __device__ __forceinline__ void product(float4 (&acc)[R]) const {
        const int row=threadIdx.x/V, col=threadIdx.x%V;
        #pragma unroll
        for (int j=0;j<BK/4;++j) {
            float4 l[R];
            #pragma unroll
            for(int r=0;r<R;++r) l[r]=a[row*R+r][j];
            const int i=col;
            float4 b0=b[4*j][i],b1=b[4*j+1][i],b2=b[4*j+2][i],b3=b[4*j+3][i];
            #pragma unroll
            for(int r=0;r<R;++r) {
                fma4(acc[r],l[r].x,b0); fma4(acc[r],l[r].y,b1);
                fma4(acc[r],l[r].z,b2); fma4(acc[r],l[r].w,b3);
            }
        }
    }
};

template<int C,int A,int R>
__device__ __forceinline__ void multiply(In x,In w,int live,float4 (&acc)[R]) {
    constexpr int V=C/4,T=A*V;
    static_assert((BK*V)%T==0);
    __shared__ Tile<C,A*R> tiles[2];
    tiles[0].template load<T,R>(x,w,live,0);
    #pragma unroll 1
    for(int k=0;k<C;k+=BK) {
        const int slot=k/BK%2;
        wait();
        if(k+BK<C) tiles[1-slot].template load<T,R>(x,w,live,k+BK);
        tiles[slot].template product<R>(acc);
    }
}

struct Job {
    In x,w,bias;
    Out y;
    int m, end;
    bool add;
};
struct Bundle { Job job[3]; };

// Every block belongs to exactly one rank and its own weight. Boundary
// blocks clamp loads to a valid row and mask the matching tail stores.
template<int C,int A,int R>
__global__ void grouped(Bundle bundle) {
    constexpr int M=A*R,V=C/4;
    int off=blockIdx.x;
    Job job=bundle.job[0];
    if(off>=bundle.job[0].end) {
        if(off<bundle.job[1].end) { off-=bundle.job[0].end; job=bundle.job[1]; }
        else { off-=bundle.job[1].end; job=bundle.job[2]; }
    }
    const int first=off*M;
    const int live=min(job.m-first,M);
    float4 acc[R]={};
    multiply<C,A,R>(job.x+first*V,job.w,live,acc);
    const int row=first+threadIdx.x/V*R, c=threadIdx.x%V;
    const float4 b=job.bias ? job.bias[c] : float4{};
    #pragma unroll
    for(int k=0;k<R;++k) {
        if(row+k>=job.m) continue;
        const int p=(row+k)*V+c;
        const float4 a=job.add ? job.y[p] : float4{};
        float4 v=acc[k];
        v.x=(v.x+a.x)+b.x; v.y=(v.y+a.y)+b.y;
        v.z=(v.z+a.z)+b.z; v.w=(v.w+a.w)+b.w;
        job.y[p]=v;
    }
}

template<int C>
inline bool channels_impl(const Layer& l,int n,int kind,bool reverse,
                     const float* const* x,float* const* y,cudaStream_t s) {
    const int ranks=kind==0 ? 1 : 3;
    Bundle tasks{};
    for(int i=0,m=n;i<ranks;++i,m*=3) {
        const auto& p=l.channel[i];
        if(!ready<C>(p) || !x[i] || !y[i] || !aligned(x[i]) || !aligned(y[i])) return false;
        const auto& f=reverse ? p.reverse : p.forward;
        tasks.job[i]={in(x[i]),in(reverse ? p.forward.w : p.reverse.w),in(f.bias),
                      out(y[i]),m,0,reverse && (kind!=2 || i==0)};
    }
    // Each CTA handles 64 rows with 128 threads for either width.
    constexpr int A=C==32?16:8,R=64/A,V=C/4;
    int blocks=0;
    for(int i=0;i<ranks;++i) {
        blocks+=(tasks.job[i].m+A*R-1)/(A*R);
        tasks.job[i].end=blocks;
    }
    grouped<C,A,R><<<blocks,A*V,0,s>>>(tasks);
    return true;
}

template<int C,int A,int R>
__global__ void start(int n,In x,In w,In b,In gain,In shift,Out z,Out y) {
    constexpr int P=R==6 ? 9 : R,V=C/4;
    const int first=blockIdx.x*A, live=min(n-first,A);
    const int atom=threadIdx.x/V, col=threadIdx.x%V;
    float4 acc[R]={};
    multiply<C,A,R>(x+first*P*V,w,live*R,acc);
    if(atom>=live) return;
    const int base=(first+atom)*P*V+col;
    const float4 bias=b ? b[col] : float4{};
    #pragma unroll
    for(int r=0;r<R;++r) {
        auto& v=acc[r];
        v.x+=bias.x; v.y+=bias.y; v.z+=bias.z; v.w+=bias.w;
    }
    if constexpr(P==1) {
        const float4 v=acc[0],res=y[base];
        if(z) z[base]=v;
        y[base]=make_float4(v.x*(1.f/(1.f+expf(-v.x)))+res.x,
                            v.y*(1.f/(1.f+expf(-v.y)))+res.y,
                            v.z*(1.f/(1.f+expf(-v.z)))+res.z,
                            v.w*(1.f/(1.f+expf(-v.w)))+res.w);
        return;
    }
    float4 norm={};
    #pragma unroll
    for(int p=0;p<P;++p) {
        constexpr bool sym=R==6;
        const auto v=acc[sym ? expand9(p) : p];
        if(z) z[base+p*V]=v;
        norm.x+=v.x*v.x; norm.y+=v.y*v.y; norm.z+=v.z*v.z; norm.w+=v.w*v.w;
    }
    const float4 g=gain[col],b0=shift[col];
    float4 scale=make_float4(1.f/(1.f+expf(-(norm.x*g.x+b0.x))),
                             1.f/(1.f+expf(-(norm.y*g.y+b0.y))),
                             1.f/(1.f+expf(-(norm.z*g.z+b0.z))),
                             1.f/(1.f+expf(-(norm.w*g.w+b0.w))));
    #pragma unroll
    for(int p=0;p<P;++p) {
        const auto v=acc[R==6 ? expand9(p) : p];
        y[base+p*V]=make_float4(v.x*scale.x,v.y*scale.y,v.z*scale.z,v.w*scale.w);
    }
}

// Form each component of dZ once in shared memory. All nine incoming
// tensor cotangents remain independent, even for a symmetric primal.
template<int C,int A,int P>
__global__ void start_pull(int n,const float* z,const float* grad,In w,const float* gain,
                           const float* shift,Out out) {
    constexpr int V=C/4;
    static_assert(BK%V==0 && BK%A==0);
    __shared__ Tile<C,A*P> tile;
    const int first=blockIdx.x*A, live=min(n-first,A);
    const int atom=threadIdx.x/V, col=threadIdx.x%V;
    const int i=first+min(atom,live-1);
    float4 acc[P]={};
    #pragma unroll 1
    for(int k=0;k<C;k+=BK) {
        if(k) __syncthreads();
        tile.template weights<A*V>(w,k);
        commit();
        // A 32-wide tile has eight output float4 columns per atom.
        // Fill both halves of the 16-channel derivative tile before GEMM.
        #pragma unroll
        for(int t=col;t<BK;t+=V) {
            const int c=k+t;
            float v[P],g[P],norm=0.f,dot=0.f;
            #pragma unroll
            for(int p=0;p<P;++p) {
                const int off=(i*P+p)*C+c;
                v[p]=z[off]; g[p]=grad[off];
                norm+=v[p]*v[p]; dot+=v[p]*g[p];
            }
            if constexpr(P==1) {
                const float a=1.f/(1.f+expf(-v[0]));
                reinterpret_cast<float*>(tile.a[atom])[t]=g[0]*(a*(1.f+v[0]*(1.f-a)));
            } else {
                const float factor=gain[c], gate=1.f/(1.f+expf(-(factor*norm+shift[c])));
                const float scale=2.f*factor*(dot*gate*(1.f-gate));
                #pragma unroll
                for(int p=0;p<P;++p)
                    reinterpret_cast<float*>(tile.a[atom*P+p])[t]=gate*g[p]+scale*v[p];
            }
        }
        wait();
        tile.template product<P>(acc);
    }
    if(atom>=live) return;
    #pragma unroll
    for(int p=0;p<P;++p) out[(i*P+p)*V+col]=acc[p];
}

template<int C>
inline bool start_fuse_impl(const Layer& l,int q,int n,bool symmetric,
                       const float* x,float* z,float* y,cudaStream_t s) {
    const auto& p=l.projection[q];
    const float *g=q?l.gate_weight[q]:nullptr, *b=q?l.gate_bias[q]:nullptr;
    constexpr int V=C/4,A2=C==32?16:8;
    if(!ready<C>(p) || !x || !y || (q && (!g || !b)) || !aligned(x) || !aligned(y) ||
       !aligned(z) || !aligned(g) || !aligned(b)) return false;
    auto launch=[&](auto atoms,auto parts) {
        constexpr int A=decltype(atoms)::value,R=decltype(parts)::value;
        start<C,A,R><<<(n-1)/A+1,A*V,0,s>>>(n,in(x),in(p.reverse.w),in(p.forward.bias),
                                          in(g),in(b),out(z),out(y));
    };
    if constexpr(C==32) {
        if(q==0) {
            launch(std::integral_constant<int,16>{},std::integral_constant<int,1>{});
            return true;
        }
    }
    if(q==1) launch(std::integral_constant<int,16>{},std::integral_constant<int,3>{});
    else if(symmetric)
        launch(std::integral_constant<int,A2>{},std::integral_constant<int,6>{});
    else launch(std::integral_constant<int,A2>{},std::integral_constant<int,9>{});
    return true;
}

template<int C>
inline bool start_grad_impl(const Layer& l,int q,int n,
                       const float* z,const float* grad,float* y,cudaStream_t s) {
    const auto& p=l.projection[q];
    const float *g=q?l.gate_weight[q]:nullptr, *b=q?l.gate_bias[q]:nullptr;
    constexpr int V=C/4,A2=C==32?16:8;
    if(!ready<C>(p) || p.reverse.bias || (q && (!g || !b)) || !z || !grad || !y || !aligned(y))
        return false;
    if constexpr(C==32) {
        if(q==0) {
            start_pull<C,16,1><<<(n-1)/16+1,16*V,0,s>>>(n,z,grad,in(p.forward.w),g,b,out(y));
            return true;
        }
    }
    if(q==1) start_pull<C,16,3><<<(n-1)/16+1,16*V,0,s>>>(n,z,grad,in(p.forward.w),g,b,out(y));
    else start_pull<C,A2,9><<<(n-1)/A2+1,A2*V,0,s>>>(n,z,grad,in(p.forward.w),g,b,out(y));
    return true;
}

inline bool channels(const Layer& l,int n,int kind,bool reverse,
                     const float* const* x,float* const* y,cudaStream_t s) {
    const int c=l.channel[0].forward.n;
    if(c==32) return channels_impl<32>(l,n,kind,reverse,x,y,s);
    return c==64 && channels_impl<64>(l,n,kind,reverse,x,y,s);
}

inline bool start_fuse(const Layer& l,int q,int n,bool symmetric,
                       const float* x,float* z,float* y,cudaStream_t s) {
    const int c=l.projection[q].forward.n;
    if(c==32) return start_fuse_impl<32>(l,q,n,symmetric,x,z,y,s);
    return c==64 && q && start_fuse_impl<64>(l,q,n,symmetric,x,z,y,s);
}

inline bool start_grad(const Layer& l,int q,int n,
                       const float* z,const float* grad,float* y,cudaStream_t s) {
    const int c=l.projection[q].forward.n;
    if(c==32) return start_grad_impl<32>(l,q,n,z,grad,y,s);
    return c==64 && q && start_grad_impl<64>(l,q,n,z,grad,y,s);
}
} // namespace channels64
