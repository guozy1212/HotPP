// Included at global scope after dense_backward.cuh in messages.cu.
#pragma once

namespace {
namespace body32_bwd {
constexpr int C=32, Warps=4;
using LayerData=dense::LayerData32;
using dense::full;

// Each center owns its directed edge IDs, including multiple images of
// the same neighbor. Only feature adjoints are shared across centers.
struct Tile {
    int2 index[C];
    float4 dir[C];
    RadialPoint point[C];
    float sum[C][4];

    __device__ __forceinline__ int load(const Geometry& g,const Radial& r,
                                        int base,int count,int c) {
        int e=-1;
        int2 id=make_int2(-1,0);
        if(c<count) {
            const int edge=g.edge_at(base+c);
            if(unsigned(edge)<unsigned(g.e)) {
                const float4 u=g.du[edge];
                const int j=g.j[edge];
                if(unsigned(j)<unsigned(g.n) && u.w>0.f && u.w<r.cutoff) {
                    const float x=u.w*r.scale;
                    const int left=min(int(x),r.origin-1);
                    id=make_int2(j,left);
                    dir[c]=make_float4(u.x,u.y,u.z,x-left);
                    point[c]=g.points[edge];
                    e=edge;
                }
            }
        }
        index[c]=id;
        return e;
    }
};

template<bool Packed>
__global__ void vjp(Geometry g,Radial r,LayerData p) {
    __shared__ dense::GateAdjoint<C> rows[Warps];
    __shared__ Tile tiles[Warps];
    const int warp=threadIdx.x/C,c=threadIdx.x%C;
    const int i=blockIdx.x*Warps+warp;
    if(i>=g.n)return;
    const int begin=bound(g.ip[i],g.e),end=bound(g.ip[i+1],g.e);
    if(begin>=end) {
        // A center with no outgoing edges can still be a source.
        if(p.pending.s) {
            float carried[13]={};
            dense::propagate(p,i,c,rows[warp],carried);
        }
        return;
    }
    Tile& tile=tiles[warp];
    int e=tile.load(g,r,begin,min(C,end-begin),c);
    dense::activation_grad(p,i,c,rows[warp]);
    __syncwarp(full);
    const auto a=dense::project_impl<Packed>(p,rows[warp],c);
    const auto* coeff=reinterpret_cast<const float4*>(r.table);
    for(int base=begin;;) {
        const int count=min(C,end-base);
        float4 incoming={};
        if(e>=0) incoming=g.grad[e];
        #pragma unroll 1
        for(int k=0;k<count;++k) {
            const int2 id=tile.index[k];
            if(id.x<0) continue;
            const float4 u=tile.dir[k];
            const auto x=read_x<Body,C>(p.x,id.x,c);
            const auto f=cubic<C,true>(r,coeff+size_t(id.y)*3*C,c,u.w,tile.point[k]);
            Features d;
            const float4 v=pullback<Body>(x,a,f,u,d);
            dense::scatter_features<C>(p.dx,id.x,c,d);
            const float sum=dense::reduce4(v.x,v.y,v.z,v.w,c);
            if(c<4) tile.sum[k][c]=sum;
        }
        __syncwarp(full);
        if(e>=0) {
            const float* s=tile.sum[c];
            add(incoming,make_float4(s[0],s[1],s[2],s[3]));
            g.grad[e]=incoming;
        }
        base+=count;
        if(base==end)break;
        e=tile.load(g,r,base,min(C,end-base),c);
        __syncwarp(full);
    }
}

} // namespace body32_bwd
} // namespace

bool body32_backward(const Geometry& g,const Radial& r,const Layer& layer,
                     const float* const* x,const float* const* z,
                     float* const* state,float* const* dx,cudaStream_t stream,
                     const float4* packed,int group_size,bool symmetric,
                     const Layer* pending,const float* const* adj) {
    using namespace body32_bwd;
    if(g.c!=C || !g.points || r.scale==0)return false;
    if(g.n<1 || g.e<0 || !g.ip || (g.e && (!g.du || !g.j || !g.grad)) ||
       !r.table || (uintptr_t(r.table)&15u) || (uintptr_t(packed)&15u) ||
       r.origin<1 || r.scale<0 || r.power<0 || r.power>16 ||
       !(0.f<=r.start && r.start<r.cutoff && double(r.scale)*r.cutoff<=r.origin) ||
       !x || !z || !state || !dx)
        throw std::invalid_argument("Unexpected body32 geometry, table or buffers");
    for(int a=0;a<3;++a) {
        const auto& f=layer.projection[a].forward;
        const auto& b=layer.projection[a].reverse;
        if(f.hi || b.hi)return false;
        if(f.n!=C || f.k!=(a?4:3)*C || b.n!=f.k || b.k!=f.n ||
           !f.w || b.bias || !x[a] || !z[a] || !state[a] || !dx[a] ||
           (a && (!layer.gate_weight[a] || !layer.gate_bias[a])))
            throw std::invalid_argument("Unexpected body32 projection or gate");
    }
    LayerData p{{{x[0],x[1],x[2]},{z[0],z[1],z[2]},{state[0],state[1],state[2]},
                      {layer.projection[0].forward.w,layer.projection[1].forward.w,
                       layer.projection[2].forward.w},
                      {dx[0],dx[1],dx[2]},layer.gate_weight[1],layer.gate_bias[1],
                      layer.gate_weight[2],layer.gate_bias[2],packed}};
    if(pending) {
        p.pending={adj[0],adj[1],adj[2]};
        p.channel={pending->channel[0].forward.w,pending->channel[1].forward.w,pending->channel[2].forward.w};
        p.carried={state[0],state[1],state[2]};
    }
    for(int a=0,count=1;a<3;++a,count*=3)
        if(cudaMemsetAsync(dx[a],0,sizeof(float)*size_t(g.n)*C*count,stream)!=cudaSuccess)
            throw std::runtime_error("Cannot initialize body32 feature adjoints");
    if(!g.e)return true;
    if(group_size==16 || group_size==8) {
        auto launch=[&](auto size,auto sym) {
            constexpr int G=decltype(size)::value;
            constexpr bool Sym=decltype(sym)::value;
            if(packed) dense::launch_group<C,G,true,Sym>(g,r,p,stream);
            else dense::launch_group<C,G,false,Sym>(g,r,p,stream);
        };
        auto group=[&](auto size) {
            if(symmetric) launch(size,std::true_type{});
            else launch(size,std::false_type{});
        };
        if(group_size==16) group(std::integral_constant<int,16>{});
        else group(std::integral_constant<int,8>{});
    } else {
        const int blocks=(g.n-1)/Warps+1;
        if(packed)vjp<true><<<blocks,C*Warps,0,stream>>>(g,r,p);
        else vjp<false><<<blocks,C*Warps,0,stream>>>(g,r,p);
    }
    const auto error=cudaPeekAtLastError();
    if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));
    return true;
}
