// Included once at the end of messages.cu, outside the anonymous namespace.
// Reuses dense_forward's radial evaluator and exactly its 46 independent sums.
// Project, apply the gates and optionally compute the next layer's channel
// transform before evicting the activated state from shared memory.
#pragma once
namespace {
namespace grouped_forward {
using namespace dense_forward;
constexpr int W=4;
struct Data {
    Input x, wt, bias;
    Output z,state;
    const float *vw,*vb,*tw,*tb;
};
struct alignas(16) Row { float v[46][C]; };
static_assert(sizeof(Row)*4==47104);

template<bool Prefetch,bool Sym=false>
__device__ __forceinline__ void accumulate_row(const Geometry& g,const Radial& r,
                                               Input x,int i,Row& dst) {
    const int c=threadIdx.x%C, lane=c%32;
    const int first=bound(g.ip[i],g.e),end=bound(g.ip[i+1],g.e);
    float v[46]={};
    for(int base=first;base<end;base+=32) {
        const Edge strip=read_edge(g,r,base+lane,end);
        const int count=min(32,end-base);
        if constexpr(Prefetch) {
            auto m=broadcast(strip,0);
            Values h{};
            if(m.source>=0) h=read_values<Sym>(x,r,c,m);
            #pragma unroll 1
            for(int k=1;k<count;k++) {
                const auto next=broadcast(strip,k);
                Values next_h{};
                if(next.source>=0) next_h=read_values<Sym>(x,r,c,next);
                if(m.source>=0) accumulate<Sym>(v,m,h);
                m=next; h=next_h;
            }
            if(m.source>=0) accumulate<Sym>(v,m,h);
        } else {
            #pragma unroll 1
            for(int k=0;k<count;k++) {
                const auto m=broadcast(strip,k);
                if(m.source>=0) accumulate<Sym>(v,m,read_values<Sym>(x,r,c,m));
            }
        }
    }
    if constexpr(Sym) {
        v[tensor(1,0)+1]=v[tensor(0,1)+1];
        v[tensor(2,0)+1]=v[tensor(0,2)+1];
        v[tensor(2,1)+1]=v[tensor(1,2)+1];
    }
    #pragma unroll
    for(int k=0;k<46;k++) dst.v[k][c]=v[k];
}

template<int P>
__device__ __forceinline__ int entry(int i,int j) {
    if constexpr(P==0) return upper(i,j);
    else return tensor(i,j)+P-1;
}

__device__ __forceinline__ float sigmoid(float a) { return 1.f/(1.f+expf(-a)); }
struct Pack { float f[W]; };

__device__ __forceinline__ Pack read_four(const float* p,int off) {
    const auto a=__ldg(reinterpret_cast<const float4*>(p+off));
    return {{a.x,a.y,a.z,a.w}};
}

struct Next {Input wt,bias; Output x; bool end;};
struct Activated {float scalar; Pack a[3];};

// Shared messages and the global transposed weights both have 16-byte
// alignment. Read four input channels, preserving the scalar FMA order.
__device__ __forceinline__ Pack take(const float* p) {
    const float4 a=*reinterpret_cast<const float4*>(p);
    return {{a.x,a.y,a.z,a.w}};
}
__device__ __forceinline__ void put(float* ptr,const Pack& v) {
    *reinterpret_cast<float4*>(ptr)=make_float4(v.f[0],v.f[1],v.f[2],v.f[3]);
}

// Within a warp the first eight lanes handle the vector. The remaining
// octets each handle one matrix row. Scalar paths 110 and 220 are traces
// of 112 and 222. The projection retains every rank-two component.
template<int P>
__device__ __forceinline__ void product(const Row& m,const Input& w,int c,int slot,int col,
                                         float& y,Pack* v) {
    constexpr int K=4;
    const int j=slot?slot-1:0;
    const int idx[3]={slot?entry<P>(j,0):1+P,slot?entry<P>(j,1):5+P,slot?entry<P>(j,2):9+P};
    const float* wt=slot?w.t:w.v;
    constexpr int offset=P==1?0:2;
    #pragma unroll 2
    for(int base=0;base<C;base+=K) {
        Pack b[K];float a[K];
        #pragma unroll
        for(int k=0;k<K;k++) {
            const int pos=(P*C+base+k)*C;
            b[k]=read_four(wt,pos+col);
            if constexpr(P<3) a[k]=__ldg(w.s+pos+c);
        }
        const Pack x[3]={take(m.v[idx[0]]+base),take(m.v[idx[1]]+base),
                             take(m.v[idx[2]]+base)};
        Pack s;
        if constexpr(P==0) s=take(m.v[0]+base);
        if constexpr(P==1 || P==2) {
            auto l=take(m.v[19+offset]+base),d=take(m.v[31+offset]+base),
                 h=take(m.v[43+offset]+base);
            #pragma unroll
            for(int k=0;k<K;k++) s.f[k]=l.f[k]+d.f[k]+h.f[k];
        }
        #pragma unroll
        for(int k=0;k<K;k++) {
            if constexpr(P<3) y=__fmaf_rn(s.f[k],a[k],y);
            #pragma unroll
            for(int p=0;p<3;p++) {
                #pragma unroll
                for(int u=0;u<4;u++) v[p].f[u]=__fmaf_rn(x[p].f[k],b[k].f[u],v[p].f[u]);
            }
        }
    }
}

template<bool Projected=false>
__device__ __forceinline__ Activated project(const Row& m,const Data& d,int i,
                                               int c,int col,int slot,bool save_higher) {
    const int sub=c%8;
    const int base=(slot?9*i+3*(slot-1):3*i)*C+col;
    const float* bias=slot?d.bias.t:d.bias.v;
    float* z=slot?d.z.t:d.z.v;
    float* state=slot?d.state.t:d.state.v;
    Pack v[3]={};
    float y=0.f;
    if constexpr(Projected) {
        y=m.v[0][c];
        #pragma unroll
        for(int p=0;p<3;p++) v[p]=take(m.v[slot ? tensor(slot-1,p)+1 : 1+4*p]+col);
    } else {
        product<0>(m,d.wt,c,slot,col,y,v);
        product<1>(m,d.wt,c,slot,col,y,v);
        product<2>(m,d.wt,c,slot,col,y,v);
        product<3>(m,d.wt,c,slot,col,y,v);
    }
    y+=d.bias.s?d.bias.s[c]:0.f;
    if(d.z.s) d.z.s[i*C+c]=y;
    const auto add=bias?read_four(bias,col):Pack{};
    const auto w=read_four(slot?d.tw:d.vw,col),b=read_four(slot?d.tb:d.vb,col);
    Activated out;
    out.scalar=__fmaf_rn(sigmoid(y),y,d.state.s[i*C+c]);
    d.state.s[i*C+c]=out.scalar;
    #pragma unroll
    for(int p=0;p<3;p++) {
        out.a[p]=take(state+base+p*C);
        #pragma unroll
        for(int u=0;u<4;u++) v[p].f[u]+=add.f[u];
        if(z) put(z+base+p*C,v[p]);
    }
    #pragma unroll
    for(int u=0;u<4;u++) {
        float norm=0.f,tensor_norm=0.f;
        #pragma unroll
        for(int p=0;p<3;p++) norm=__fmaf_rn(v[p].f[u],v[p].f[u],norm);
        #pragma unroll
        for(int row=1;row<=3;row++) {
            #pragma unroll
            for(int p=0;p<3;p++) {
                const float q=__shfl_sync(all,v[p].f[u],sub+8*row);
                tensor_norm=__fmaf_rn(q,q,tensor_norm);
            }
        }
        const float gate=sigmoid(__fmaf_rn(slot?tensor_norm:norm,w.f[u],b.f[u]));
        #pragma unroll
        for(int p=0;p<3;p++) out.a[p].f[u]=__fmaf_rn(gate,v[p].f[u],out.a[p].f[u]);
    }
    // The final layer only carries the scalar residual. Its higher ranks
    // are consumed by channels() and then replaced by the readout adjoints.
    if(save_higher) {
        #pragma unroll
        for(int p=0;p<3;p++) put(state+base+p*C,out.a[p]);
    }
    return out;
}

// Reuse the shared message storage for the just-activated local state.
// Only the next layer's transformed inputs may be computed ahead of
// the grid boundary. Its neighborhood traversal remains a separate launch.
template<bool Projected=false>
__device__ __forceinline__ void channels(const Row& m,const Next& next,int i,
                                         int c,int col,int slot) {
    const float* wt=slot?next.wt.t:next.wt.v;
    const float* bias=slot?next.bias.t:next.bias.v;
    const int base=(slot?9*i+3*(slot-1):3*i)*C+col;
    float* dst=slot?next.x.t:next.x.v;
    float s=0.f;
    Pack y[3]={};
    if constexpr(Projected) {
        s=m.v[0][c];
        #pragma unroll
        for(int p=0;p<3;p++) y[p]=take(m.v[1+3*slot+p]+col);
    } else {
        #pragma unroll 4
        for(int k=0;k<C;k++) {
            const Pack w=read_four(wt,k*C+col);
            s=__fmaf_rn(m.v[0][k],__ldg(next.wt.s+k*C+c),s);
            #pragma unroll
            for(int p=0;p<3;p++) {
                const float q=m.v[1+slot*3+p][k];
                #pragma unroll
                for(int u=0;u<4;u++) y[p].f[u]=__fmaf_rn(q,w.f[u],y[p].f[u]);
            }
        }
    }
    next.x.s[i*C+c]=s+(next.bias.s?next.bias.s[c]:0.f);
    const auto add=bias?read_four(bias,col):Pack{};
    #pragma unroll
    for(int p=0;p<3;p++) {
        #pragma unroll
        for(int u=0;u<4;u++) y[p].f[u]+=add.f[u];
        put(dst+base+p*C,y[p]);
    }
}

#include "body64_tensor.cuh"

template<bool Cross,int Centers,bool Prefetch,bool Sym=false>
__global__ void body(Geometry g,Radial r,Data d,Next next) {
    constexpr int Atoms=Centers;
    __shared__ Row rows[Atoms];
    const int atom=threadIdx.x/C,c=threadIdx.x%C,i=blockIdx.x*Atoms+atom;
    const int slot=(c%32)/8,col=(c/32*8+c%8)*4;
    if(i<g.n) accumulate_row<Prefetch,Sym>(g,r,d.x,i,rows[atom]);
    __syncthreads();
    Activated v;
    if(i<g.n) v=project(rows[atom],d,i,c,col,slot,!Cross || !next.end);
    if constexpr(Cross) {
        __syncthreads();
        if(i<g.n) {
            rows[atom].v[0][c]=v.scalar;
            #pragma unroll
            for(int p=0;p<3;p++) {
                #pragma unroll
                for(int u=0;u<4;u++) rows[atom].v[1+3*slot+p][col+u]=v.a[p].f[u];
            }
        }
        __syncthreads();
        if(i<g.n) channels(rows[atom],next,i,c,col,slot);
    }
}

inline bool aligned(const void* p) {return !(uintptr_t(p)&15);}
} // namespace grouped_forward
} // namespace

bool body64_tc_supported() {
    cudaFuncAttributes attr{};
    const auto status=cudaFuncGetAttributes(&attr,grouped_forward::tc64::body_tc<true>);
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return attr.ptxVersion>=80 && attr.binaryVersion>=80;
}

void pack_body64(Body64Weights* dst,const Layer& layer,const Layer& after,cudaStream_t stream) {
    using grouped_forward::tc64::pack_weights;
    for(int q=1;q<3;q++) {
        pack_weights<4><<<32,128,0,stream>>>(dst->projection[q-1],layer.projection[q].forward.w);
        pack_weights<1><<<8,128,0,stream>>>(dst->channel[q-1],after.channel[q].forward.w);
    }
}

bool grouped_message_forward(const Geometry& g,const Radial& r,const Layer& layer,
                   const float* const* x,float* const* z,float* const* state,
                   const Layer& after,float* const* nextx,bool end,bool& prepared,cudaStream_t stream,
                   bool symmetric,const Body64Weights* packed) {
    using namespace grouped_forward;
    prepared=false;
    if(g.c!=64 || !g.points || g.n<1 || g.n>=INT32_MAX/(64*51) || g.e<1 ||
       !r.table || !aligned(r.table) || r.scale<=0 || r.origin<1 ||
       r.origin>=INT32_MAX/(64*12) || r.power<0 || r.power>16 ||
       !(r.start>=0.f && r.start<r.cutoff && double(r.scale)*r.cutoff<=r.origin) ||
       !x || !state || !g.ip || !g.io || !g.du || !g.j) return false;
    bool cross=nextx!=nullptr;
    for(int q=0;q<3;q++) {
        const auto& p=layer.projection[q];
        const auto& f=p.forward;
        const auto& b=p.reverse;
        if(!f.w || !b.w || f.hi || b.hi || f.k!=(q?256:192) || f.n!=64 ||
           b.k!=64 || b.n!=f.k || b.bias || !aligned(b.w) || !aligned(f.bias) ||
           (q && (!layer.gate_weight[q] || !aligned(layer.gate_weight[q]) ||
                  !layer.gate_bias[q] || !aligned(layer.gate_bias[q]))) ||
           !state[q] || !x[q] || state[q]==x[q] || !aligned(state[q]) ||
           (z && (!z[q] || z[q]==x[q] || z[q]==state[q] || !aligned(z[q])))) return false;
        // The transformed input belongs to the next layer, while this
        // layer's x and z must remain available throughout its backward pass.
        const auto& a=after.channel[q];
        if(!cross || a.forward.hi || a.reverse.hi || a.forward.n!=64 || a.forward.k!=64 ||
           a.reverse.k!=64 || a.reverse.n!=64 || !a.forward.w || !a.reverse.w ||
           !aligned(a.reverse.w) || !aligned(a.forward.bias) || !nextx[q] ||
           nextx[q]==state[q] || nextx[q]==x[q] || (z && nextx[q]==z[q]) || !aligned(nextx[q]))
            cross=false;
    }
    const Data d{{x[0],x[1],x[2]},
        {layer.projection[0].reverse.w,layer.projection[1].reverse.w,layer.projection[2].reverse.w},
        {layer.projection[0].forward.bias,layer.projection[1].forward.bias,layer.projection[2].forward.bias},
        z ? Output{z[0],z[1],z[2]} : Output{}, {state[0],state[1],state[2]},
        layer.gate_weight[1],layer.gate_bias[1],layer.gate_weight[2],layer.gate_bias[2]};
    Next next{};
    if(cross) {
        next.wt={after.channel[0].reverse.w,after.channel[1].reverse.w,after.channel[2].reverse.w};
        next.bias={after.channel[0].forward.bias,after.channel[1].forward.bias,after.channel[2].forward.bias};
        next.x={nextx[0],nextx[1],nextx[2]};
        next.end=end;
    }
    auto run=[&](auto count,auto prefetch) {
        constexpr int Centers=decltype(count)::value;
        constexpr bool pf=decltype(prefetch)::value;
        const int blocks=(g.n-1)/Centers+1;
        if(cross && symmetric) grouped_forward::body<true,Centers,pf,true><<<blocks,Centers*64,0,stream>>>(g,r,d,next);
        else if(cross) grouped_forward::body<true,Centers,pf><<<blocks,Centers*64,0,stream>>>(g,r,d,next);
        else grouped_forward::body<false,Centers,pf><<<blocks,Centers*64,0,stream>>>(g,r,d,next);
    };
    // A small dense graph cannot fill the GPU with four centers per block.
    // Overlap the next feature and coefficient loads only when there are
    // too few blocks to hide latency. Larger graphs keep the lighter loop.
    if(packed) {
        const int blocks=(g.n-1)/4+1;
        if(cross && symmetric) tc64::body_tc<true,true><<<blocks,256,0,stream>>>(g,r,d,next,packed);
        else if(cross) tc64::body_tc<true><<<blocks,256,0,stream>>>(g,r,d,next,packed);
        else tc64::body_tc<false><<<blocks,256,0,stream>>>(g,r,d,next,packed);
    } else if(g.n<=256 && g.e>=16*g.n) run(std::integral_constant<int,1>{},std::true_type{});
    else run(std::integral_constant<int,4>{},std::false_type{});
    prepared=cross;
    const auto status=cudaPeekAtLastError();
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return true;
}
