// Included once at the end of messages.cu, outside the anonymous namespace.
// Reuses dense_forward's radial evaluator and exactly its 46 independent sums.
// Project all body ranks before exposing anything to global memory except z,
// when needed, and the activated state. No K partition, tensor cores or TF32.
#pragma once
namespace {
namespace grouped_forward {
using namespace dense_forward;
constexpr int W=4, Centers=4;
struct Data {
    Input x, wt, bias;
    Output z,state;
    const float *vw,*vb,*tw,*tb;
};
struct Row { float v[46][C]; };
static_assert(sizeof(Row)*Centers==47104);

__device__ __forceinline__ void accumulate_row(const Geometry& g,const Radial& r,
                                               Input x,int i,Row& dst) {
    const int c=threadIdx.x%C, lane=c%32;
    const int first=bound(g.ip[i],g.e),end=bound(g.ip[i+1],g.e);
    float v[46]={};
    for(int base=first;base<end;base+=32) {
        const Edge strip=read_edge(g,r,base+lane,end);
        const int count=min(32,end-base);
        #pragma unroll 1
        for(int k=0;k<count;k++) {
            const auto m=broadcast(strip,k);
            if(m.source>=0) accumulate(v,m,read_values(x,r,c,m));
        }
    }
    #pragma unroll
    for(int k=0;k<46;k++) dst.v[k][c]=v[k];
}

// Scalar paths 110 and 220 are traces of 112 and 222 respectively.
template<int P>
__device__ __forceinline__ float scalar(const Row& a,int k) {
    if constexpr(P==0) return a.v[0][k];
    constexpr int off=P==1?0:2;
    return a.v[tensor(0,0)+off][k]+a.v[tensor(1,1)+off][k]+a.v[tensor(2,2)+off][k];
}
template<int P>
__device__ __forceinline__ int entry(int i,int j) {
    if constexpr(P==0) return upper(i,j);
    else return tensor(i,j)+P-1;
}

__device__ __forceinline__ float sigmoid(float a) { return 1.f/(1.f+expf(-a)); }
__device__ __forceinline__ void store_scalar(float y,const Data& d,int i,int c) {
    const int t=i*C+c;
    y+=d.bias.s?d.bias.s[c]:0.f;
    d.z.s[t]=y;
    d.state.s[t]=__fmaf_rn(y,sigmoid(y),d.state.s[t]);
}

struct Pack { float f[W]; };

__device__ __forceinline__ Pack read_four(const float* p,int off) {
    const auto a=__ldg(reinterpret_cast<const float4*>(p+off));
    return {{a.x,a.y,a.z,a.w}};
}

// Vector mapping: each warp handles a slice of the output channels. The
// first eight lanes handle rank 1, the other three octets each take one
// row of rank 2. Their projections never need a cross-lane K reduction.
template<int P>
__device__ __forceinline__ void project_pack(const Row& a,const Data& d,int slot,int col,
                                              int scalar_col,float& sum,Pack* y) {
    const float *wt=slot?d.wt.t:d.wt.v;
    // Avoid even forming negative tensor indices in the vector octet.
    const int j=slot?slot-1:0;
    const int idx[3]={slot?entry<P>(j,0):1+P,slot?entry<P>(j,1):5+P,slot?entry<P>(j,2):9+P};
    #pragma unroll 4
    for(int k=0;k<C;k++) {
        const int pos=(P*C+k)*C;
        const Pack w=read_four(wt,pos+col);
        if constexpr(P<3)
            sum=__fmaf_rn(scalar<P>(a,k),__ldg(d.wt.s+pos+scalar_col),sum);
        #pragma unroll
        for(int b=0;b<3;b++) {
            const float x=a.v[idx[b]][k];
            #pragma unroll
            for(int u=0;u<W;u++) y[b].f[u]=__fmaf_rn(x,w.f[u],y[b].f[u]);
        }
    }
}

__device__ __forceinline__ void project_row(const Row& a,const Data& d,int i) {
    const int local=threadIdx.x%C;
    const int lane=local%32, slot=lane/8, sub=lane%8;
    const int col=(local/32*8+sub)*W,c=local;
    Pack values[3]={};
    float s=0.f;
    project_pack<0>(a,d,slot,col,c,s,values);
    project_pack<1>(a,d,slot,col,c,s,values);
    project_pack<2>(a,d,slot,col,c,s,values);
    project_pack<3>(a,d,slot,col,c,s,values);
    store_scalar(s,d,i,c);
    const int base=(slot?i*9+3*(slot-1):i*3)*C+col;
    const float *bias=slot?d.bias.t:d.bias.v;
    const auto add=bias?read_four(bias,col):Pack{};
    const auto weight=read_four(slot?d.tw:d.vw,col),offset=read_four(slot?d.tb:d.vb,col);
    float *z=slot?d.z.t:d.z.v,*state=slot?d.state.t:d.state.v;
    const int source=sub+8;
    #pragma unroll
    for(int u=0;u<W;u++) {
        float norm=0.f;
        #pragma unroll
        for(int b=0;b<3;b++) {
            float& v=values[b].f[u];
            v+=add.f[u];
            norm=__fmaf_rn(v,v,norm);
        }
        // The four octets cover identical output-channel ranges. Slot
        // zero uses its own norm. The other octets sum all nine entries.
        float tensor_norm=0.f;
        #pragma unroll
        for(int j=0;j<3;j++) {
            #pragma unroll
            for(int b=0;b<3;b++) {
                const float v=__shfl_sync(all,values[b].f[u],source+8*j);
                tensor_norm=__fmaf_rn(v,v,tensor_norm);
            }
        }
        const float gate_value=sigmoid(__fmaf_rn(slot?tensor_norm:norm,weight.f[u],offset.f[u]));
        #pragma unroll
        for(int b=0;b<3;b++) {
            const int t=base+b*C+u;
            const float v=values[b].f[u];
            z[t]=v;
            state[t]=__fmaf_rn(gate_value,v,state[t]);
        }
    }
}

// Two whole warps per center. All threads, even for tail centers, join
// the barrier before reading 46 shared components across the channels.
__global__ void body(Geometry g,Radial r,Data d) {
    const int atom=threadIdx.x/C;
    const int i=blockIdx.x*Centers+atom;
    __shared__ Row rows[Centers];
    if(i<g.n) accumulate_row(g,r,d.x,i,rows[atom]);
    __syncthreads();
    if(i<g.n) project_row(rows[atom],d,i);
}
} // namespace grouped_forward
} // namespace

bool grouped_message_forward(const Geometry& g,const Radial& r,const Layer& layer,
                  const float* const* x,float* const* z,float* const* state,cudaStream_t stream) {
    if(!g.heads || !z || g.c!=64 || !g.points || g.n<=0 || g.n>=INT32_MAX/(64*51) ||
       g.e<16*g.n || g.e>=INT32_MAX/3 || !r.table || r.origin<=0 ||
       r.origin>=INT32_MAX/(12*64) || r.scale<=0 || r.power<0 || r.power>16 ||
       !(r.start>=0.f && r.start<r.cutoff && double(r.scale)*r.cutoff<=r.origin) ||
       !x || !state || !g.ip || !g.io || !g.j || !g.du || uintptr_t(r.table)%16)
        return false;
    for(int q=0;q<3;q++) {
        const Linear& f=layer.projection[q].forward;
        const Linear& b=layer.projection[q].reverse;
        if(f.n!=64 || f.k!=(q?256:192) || b.n!=f.k || b.k!=64 ||
           f.hi || b.hi || !b.w || !f.w || b.bias || !x[q] || !state[q] ||
           !z[q] || z[q]==x[q] || z[q]==state[q] ||
           (q && (!layer.gate_weight[q] || !layer.gate_bias[q])) ||
           ((uintptr_t(b.w)|uintptr_t(f.bias)|uintptr_t(layer.gate_weight[q])|
             uintptr_t(layer.gate_bias[q]))&15u)) return false;
    }
    const grouped_forward::Data d{{x[0],x[1],x[2]},
        {layer.projection[0].reverse.w,layer.projection[1].reverse.w,layer.projection[2].reverse.w},
        {layer.projection[0].forward.bias,layer.projection[1].forward.bias,layer.projection[2].forward.bias},
        {z[0],z[1],z[2]}, {state[0],state[1],state[2]},
        layer.gate_weight[1],layer.gate_bias[1],layer.gate_weight[2],layer.gate_bias[2]};
    constexpr int centers=grouped_forward::Centers;
    grouped_forward::body<<<(g.n-1)/centers+1,centers*64,0,stream>>>(g,r,d);
    const auto err=cudaPeekAtLastError();
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
    return true;
}
