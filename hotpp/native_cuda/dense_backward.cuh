// Dense 64-channel body adjoint. Included once from messages.cu so that
// the general radial evaluator and path definitions remain shared.
#pragma once

namespace {
namespace dense {
constexpr int C=64;
constexpr unsigned full=0xffffffffu;

// Pairing with the 11 messages, p=v.u and q=T u:
// f0(a s + m.v + Z:T) + f1(b p + s l.u + o.q + v.Wu)
//                     + f2(d q.u + s u.Ru + p n.u + q.Hu).
// Absorb bI into W, dI into H, and symmetrize ONLY R. This is exact in
// real arithmetic, including the two occurrences of u in the 220 path.
struct Compact {
    float a,l[3],m[3],n[3],o[3];
    float r00,r01,r02,r11,r12,r22;
    float w[3][3],h[3][3],z[3][3];
};
static_assert(sizeof(Compact)==46*sizeof(float));

__device__ __forceinline__ Compact pack(const Adjoint& g) {
    Compact a;
    a.a=g.a;
    a.r00=2.f*g.r[0][0]; a.r11=2.f*g.r[1][1]; a.r22=2.f*g.r[2][2];
    a.r01=g.r[0][1]+g.r[1][0];
    a.r02=g.r[0][2]+g.r[2][0];
    a.r12=g.r[1][2]+g.r[2][1];
    #pragma unroll
    for(int k=0;k<3;++k) {
        a.l[k]=g.l[k]; a.m[k]=g.m[k]; a.n[k]=g.n[k]; a.o[k]=g.o[k];
        #pragma unroll
        for(int b=0;b<3;++b) {
            a.w[k][b]=g.w[k][b]+(k==b ? g.b : 0.f);
            a.h[k][b]=g.h[k][b]+(k==b ? g.d : 0.f);
            a.z[k][b]=g.z[k][b];
        }
    }
    return a;
}

// Reduce four components in parallel. Lane 0..3 owns x, y, z and distance.
__device__ __forceinline__ float reduce4(float x,float y,float z,float d,int lane) {
    const bool hi=lane&1,last=lane&2;
    const float a=(hi?y:x)+__shfl_xor_sync(full,hi?x:y,1);
    const float b=(hi?d:z)+__shfl_xor_sync(full,hi?z:d,1);
    float v=(last?b:a)+__shfl_xor_sync(full,last?a:b,2);
    v+=__shfl_xor_sync(full,v,4);
    v+=__shfl_xor_sync(full,v,8);
    return v+__shfl_xor_sync(full,v,16);
}

// The direct path scatters each row as soon as it is ready. A warp sharing
// x over several centers keeps the very same derivatives in registers.
template<bool Grouped,bool Sym=false>
__device__ __forceinline__ float edge(const Features& x,Output dx,int j,int c,float4 u,
                                      const Compact& a,const Factors& f,Features* local=nullptr) {
    static_assert(!Sym || Grouped);
    const size_t base=size_t(j)*C;
    const float s=x.s;
    const float* vec=x.v;
    const float dir[3]={u.x,u.y,u.z};
    const float p=dot3(vec,dir);
    const float lu=dot3(a.l,dir),nu=dot3(a.n,dir);
    const float ru[3]={a.r00*u.x+a.r01*u.y+a.r02*u.z,
                       a.r01*u.x+a.r11*u.y+a.r12*u.z,
                       a.r02*u.x+a.r12*u.y+a.r22*u.z};
    const float uru=.5f*dot3(ru,dir);
    const float f0=f.f[0],f1=f.f[1],f2=f.f[2];
    const float ds=a.a*f0 + lu*f1 + uru*f2;
    if constexpr(Grouped) local->s=__fadd_rn(local->s,ds);
    else atomicAdd(dx.s+base+c,ds);
    float df0=a.a*s + dot3(a.m,vec);
    float df1=s*lu,df2=s*uru + p*nu;
    float du[3];
    #pragma unroll
    for(int b=0;b<3;++b) {
        if constexpr(Grouped)
            du[b]=(f2*nu)*vec[b]+((f2*p)*a.n[b]+((s*f2)*ru[b]+(s*f1)*a.l[b]));
        else du[b]=(s*f1)*a.l[b]+f2*(s*ru[b]+p*a.n[b]+nu*vec[b]);
    }
    #pragma unroll
    for(int k=0;k<3;++k) {
        const float* row=x.t[k];
        const float q=dot3(row,dir);
        const float wu=dot3(a.w[k],dir),hu=dot3(a.h[k],dir);
        const float dq=f1*a.o[k]+f2*hu;
        const float dv=f0*a.m[k]+f1*wu+(f2*nu)*dir[k];
        if constexpr(Grouped) local->v[k]=__fadd_rn(local->v[k],dv);
        else atomicAdd(dx.v+3*base+k*C+c,dv);
        if constexpr(Grouped) {
            // Accumulate each product into the running sum with one rounding.
            #pragma unroll
            for(int b=0;b<3;++b) if(!Sym || b>=k) df0=__fmaf_rn(a.z[k][b],row[b],df0);
            df1=__fmaf_rn(vec[k],wu,__fmaf_rn(a.o[k],q,df1));
        } else {
            df0+=dot3(a.z[k],row);
            df1+=vec[k]*wu+a.o[k]*q;
        }
        df2+=q*hu;
        #pragma unroll
        for(int b=0;b<3;++b) {
            const float dt=f0*a.z[k][b]+dq*dir[b];
            if constexpr(Sym) {
                // The upper triangle stores a derivative with respect to
                // both tied entries. Z is already folded, dq*u is not.
                if(b>=k)
                    local->t[k][b]=__fmaf_rn(dq,dir[b],__fmaf_rn(f0,a.z[k][b],local->t[k][b]));
                else local->t[b][k]=__fmaf_rn(dq,dir[b],local->t[b][k]);
            } else if constexpr(Grouped) local->t[k][b]=__fadd_rn(local->t[k][b],dt);
            else atomicAdd(dx.t+9*base+(3*k+b)*C+c,dt);
            if constexpr(Grouped) {
                du[b]=__fmaf_rn(f1*vec[k],a.w[k][b],du[b]);
                du[b]=__fmaf_rn(f2*q,a.h[k][b],du[b]);
                du[b]=__fmaf_rn(dq,row[b],du[b]);
            } else du[b]+=(f1*vec[k])*a.w[k][b]+(f2*q)*a.h[k][b]+dq*row[b];
        }
    }
    return reduce4(du[0],du[1],du[2],f.df[0]*df0+f.df[1]*df1+f.df[2]*df2,c&31);
}

struct Entry { int e,j; float4 u; };

__device__ __forceinline__ Entry load(const Geometry& g,const Radial& r,int pos,int end) {
    Entry out={};
    out.j=-1;
    if(pos>=end) return out;
    const int e=g.io[pos];
    if(unsigned(e)>=unsigned(g.e)) return out;
    out.e=e;
    out.u=g.du[e];
    if(out.u.w>=0.f && out.u.w<r.cutoff) out.j=g.j[e];
    return out;
}

__device__ __forceinline__ Entry broadcast(const Entry& item,int k) {
    Entry out;
    out.e=__shfl_sync(full,item.e,k);
    out.j=__shfl_sync(full,item.j,k);
    out.u.x=__shfl_sync(full,item.u.x,k);
    out.u.y=__shfl_sync(full,item.u.y,k);
    out.u.z=__shfl_sync(full,item.u.z,k);
    out.u.w=__shfl_sync(full,item.u.w,k);
    return out;
}

struct LayerData {
    Input x, z, state, weights;
    Output dx;
    const float *vw, *vb, *tw, *tb;
    const float4* packed;
};
struct LayerData32 : LayerData {
    Input pending{},channel{};
    Output carried{};
};
template<int Width>
using DataFor=std::conditional_t<Width==32,LayerData32,LayerData>;

// Vectorize the four broadcasts of the adjoints without changing any
// accumulations or assumptions about symmetry. One row: 13 x C FP32.
template<int Width>
struct alignas(16) GateAdjoint {
    float4 sv[Width],lo[Width],hi[Width];
    float last[Width];
};

using GateGrad=GateAdjoint<C>;

// One warp computes dX @ W + residual for all 13 components at once.
__device__ __forceinline__ void propagate(const LayerData32& p,int i,int c,
                                           GateAdjoint<32>& buf,float* v) {
    constexpr int D=32;
    const int base=i*D+c;
    const float* u=p.pending.v+3*i*D+c;
    const float* t=p.pending.t+9*i*D+c;
    buf.sv[c]=make_float4(p.pending.s[base],u[0],u[D],u[2*D]);
    buf.lo[c]=make_float4(t[0],t[D],t[2*D],t[3*D]);
    buf.hi[c]=make_float4(t[4*D],t[5*D],t[6*D],t[7*D]);
    buf.last[c]=t[8*D];
    __syncwarp(full);
    #pragma unroll 4
    for(int k=0;k<D;++k) {
        const int off=k*D+c;
        const float ws=p.channel.s[off],wv=p.channel.v[off],wt=p.channel.t[off];
        const float4 a=buf.sv[k],b=buf.lo[k],d=buf.hi[k];
        v[0]+=a.x*ws;
        v[1]+=a.y*wv; v[2]+=a.z*wv; v[3]+=a.w*wv;
        v[4]+=b.x*wt; v[5]+=b.y*wt; v[6]+=b.z*wt; v[7]+=b.w*wt;
        v[8]+=d.x*wt; v[9]+=d.y*wt; v[10]+=d.z*wt; v[11]+=d.w*wt;
        v[12]+=buf.last[k]*wt;
    }
    __syncwarp(full);
    v[0]+=p.state.s[base];
    p.carried.s[base]=v[0];
    #pragma unroll
    for(int a=0;a<3;++a) {
        const int j=(i*3+a)*D+c;
        v[1+a]+=p.state.v[j];
        p.carried.v[j]=v[1+a];
    }
    #pragma unroll
    for(int a=0;a<9;++a) {
        const int j=(i*9+a)*D+c;
        v[4+a]+=p.state.t[j];
        p.carried.t[j]=v[4+a];
    }
}

template<int D,int Width,bool Delayed>
__device__ __forceinline__ void gate_grad(const float* z, const float* incoming,
                                       const float* weights, const float* bias,
                                       int i, int c, float* out,const float* local) {
    const int base = (i*D)*Width+c;
    float values[D], grads[D], norm=0.f, dot=0.f;
    #pragma unroll
    for(int a=0;a<D;++a) {
        values[a]=z[base+a*Width];
        grads[a]=Delayed?local[a]:incoming[base+a*Width];
        norm += values[a]*values[a];
        dot += grads[a]*values[a];
    }
    const float w=weights[c];
    const float gate=1.f/(1.f+expf(-(w*norm + bias[c])));
    const float scale=2.f*w*(dot*gate*(1.f-gate));
    #pragma unroll
    for(int a=0;a<D;++a)
        out[a]=gate*grads[a]+scale*values[a];
}

template<bool Delayed,int Width>
__device__ __forceinline__ void activate_with_carry(const DataFor<Width>& p, int i, int c, GateAdjoint<Width>& out) {
    const int k=i*Width+c;
    const float value=p.z.s[k], s=1.f/(1.f+expf(-value));
    float adj[13]={};
    if constexpr(Delayed) propagate(p,i,c,out,adj);
    const float a=(Delayed?adj[0]:p.state.s[k])*(s*(1.f+value*(1.f-s)));
    float v[3],t[9];
    gate_grad<3,Width,Delayed>(p.z.v,p.state.v,p.vw,p.vb,i,c,v,Delayed?adj+1:nullptr);
    gate_grad<9,Width,Delayed>(p.z.t,p.state.t,p.tw,p.tb,i,c,t,Delayed?adj+4:nullptr);
    out.sv[c]=make_float4(a,v[0],v[1],v[2]);
    out.lo[c]=make_float4(t[0],t[1],t[2],t[3]);
    out.hi[c]=make_float4(t[4],t[5],t[6],t[7]);
    out.last[c]=t[8];
}
template<int Width>
__device__ __forceinline__ void activation_grad(const DataFor<Width>& p,int i,int c,GateAdjoint<Width>& out) {
    if constexpr(Width==32) {
        if(p.pending.s) {
            activate_with_carry<true>(p,i,c,out);
            return;
        }
    }
    activate_with_carry<false>(p,i,c,out);
}
// G = dZ @ W. Each weight is used in exactly the original path order.
// Compact plans store all paths for a (k,c) pair in one aligned vector.
// The ordinary row-major view remains available for other plans.
template<int Paths, bool Packed, int Width>
__device__ __forceinline__ float4 path_weights(const float* src,const float4* packed,
                                               int rank,int k,int c) {
    if constexpr(Packed) return __ldg(packed+(rank*Width+k)*Width+c);
    const float* row=src+k*Paths*Width+c;
    return make_float4(row[0],row[Width],row[2*Width],Paths==4?row[3*Width]:0.f);
}
template<bool Packed,int Width>
__device__ __forceinline__ Adjoint project_impl(
        const LayerData& p,const GateAdjoint<Width>& dz,int c) {
    Adjoint g={};
    #pragma unroll 2
    for(int k=0;k<Width;++k) {
        const float4 ws=path_weights<3,Packed,Width>(p.weights.s,p.packed,0,k,c);
        const float4 wv=path_weights<4,Packed,Width>(p.weights.v,p.packed,1,k,c);
        const float4 wt=path_weights<4,Packed,Width>(p.weights.t,p.packed,2,k,c);
        const float4 sv=dz.sv[k],lo=dz.lo[k],hi=dz.hi[k];
        const float s=sv.x,vv[]={sv.y,sv.z,sv.w};
        const float mat[]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w,dz.last[k]};
        g.a=__fmaf_rn(s,ws.x,g.a);
        g.b=__fmaf_rn(s,ws.y,g.b);
        g.d=__fmaf_rn(s,ws.z,g.d);
        #pragma unroll
        for(int a=0;a<3;++a) {
            const float v=vv[a];
            g.l[a]=__fmaf_rn(v,wv.x,g.l[a]);
            g.m[a]=__fmaf_rn(v,wv.y,g.m[a]);
            g.n[a]=__fmaf_rn(v,wv.z,g.n[a]);
            g.o[a]=__fmaf_rn(v,wv.w,g.o[a]);
            #pragma unroll
            for(int b=0;b<3;++b) {
                const float t=mat[3*a+b];
                g.r[a][b]=__fmaf_rn(t,wt.x,g.r[a][b]);
                g.w[a][b]=__fmaf_rn(t,wt.y,g.w[a][b]);
                g.z[a][b]=__fmaf_rn(t,wt.z,g.z[a][b]);
                g.h[a][b]=__fmaf_rn(t,wt.w,g.h[a][b]);
            }
        }
    }
    return g;
}

__device__ __forceinline__ Adjoint project(const LayerData& p,const GateGrad& dz,int c) {
    return p.packed ? project_impl<true>(p,dz,c) : project_impl<false>(p,dz,c);
}

struct Neighbor {
    // The fourth coordinate is the fraction within the radial interval.
    int4 id;
    float4 u;
    RadialPoint gate;
};

// The first descriptor group is prepared in parallel with activation_grad.
// Subsequent groups only occur for centers with more than 64 neighbours.
struct Neighbors {
    int4 id[C];
    float4 u[C];
    RadialPoint gate[C];

    __device__ __forceinline__ void prepare(const Geometry& g,const Radial& r,
                                            int pos,int end,int c) {
        Neighbor a{};
        a.id.x=-1;
        if(pos<end) {
            int e=g.io[pos];
            if(unsigned(e)<unsigned(g.e)) {
                const int j=g.j[e];
                const float4 d=g.du[e];
                if(unsigned(j)<unsigned(g.n) && d.w>=0.f && d.w<r.cutoff) {
                    const float x=d.w*r.scale;
                    const int left=min(int(x),r.origin-1);
                    a.id=make_int4(e,j,left*3*C,0);
                    a.u=make_float4(d.x,d.y,d.z,x-left);
                    a.gate=g.points[e];
                }
            }
        }
        id[c]=a.id;
        u[c]=a.u;
        gate[c]=a.gate;
    }
    __device__ __forceinline__ Neighbor get(int k) const {
        return {id[k],u[k],gate[k]};
    }
};

// Share the decoded edge once per center and fetch the next set of
// radial coefficients before evaluating the current one. An excluded
// edge uses safe coefficient row zero and contributes no derivative.
__global__ void pipelined_vjp(Geometry g,Radial r,LayerData data) {
    __shared__ GateGrad dz;
    __shared__ Neighbors neighbors;
    const int i=blockIdx.x,c=threadIdx.x,lane=c&31;
    const int begin=bound(g.ip[i],g.e),end=bound(g.ip[i+1],g.e);
    if(begin>=end) return;
    neighbors.prepare(g,r,begin+c,end,c);
    activation_grad(data,i,c,dz);
    __syncthreads();
    const auto a=pack(project(data,dz,c));
    const auto* coeff=reinterpret_cast<const float4*>(r.table);
    for(int base=begin;base<end;base+=C) {
        if(base>begin) {
            __syncthreads();
            neighbors.prepare(g,r,base+c,end,c);
            __syncthreads();
        }
        const int count=min(C,end-base);
        auto m=neighbors.get(0);
        auto queued=read_coefficients<C>(coeff+m.id.z,c);
        #pragma unroll 1
        for(int k=0;k<count;++k) {
            const auto next=neighbors.get(min(k+1,count-1));
            const auto current=queued;
            if(k+1<count) queued=read_coefficients<C>(coeff+next.id.z,c);
            if(m.id.x>=0) {
                const Factors f=evaluate_cubic<true>(r,current,m.u.w,m.gate);
                const float sum=edge<false>(read_x<Body,C>(data.x,m.id.y,c),data.dx,m.id.y,c,m.u,a,f);
                if(lane<4)atomicAdd(reinterpret_cast<float*>(g.grad+m.id.x)+lane,sum);
            }
            m=next;
        }
    }
}

// Each of the two warps reduces 32 channels into four lanes. Store one
// result per warp, then add both to the geometry adjoint left by deeper
// layers, once per edge. Each row tile needs a single barrier in the
// common case of <=32 neighbors. Disjoint rows own disjoint edge IDs.
struct alignas(16) EdgeTile {
    float sums[2][32][4];
    int ids[32];

    __device__ __forceinline__ void put(int k,int c,int e,float value) {
        if(c==0) ids[k]=e;
        if((c&31)<4) sums[c>>5][k][c&31]=value;
    }
    __device__ __forceinline__ void flush(float4* grad,int count) const {
        const int k=threadIdx.x;
        if(k<count) {
            const int e=ids[k];
            if(e>=0) {
                float4 a=grad[e];
                a.x+=sums[0][k][0]+sums[1][k][0];
                a.y+=sums[0][k][1]+sums[1][k][1];
                a.z+=sums[0][k][2]+sums[1][k][2];
                a.w+=sums[0][k][3]+sums[1][k][3];
                grad[e]=a;
            }
        }
    }
};

template<bool Shared, bool Tiled=false>
__global__ void body_vjp(Geometry g,Radial r,LayerData data){
    __shared__ GateGrad dz;
    __shared__ EdgeTile tile;
    const int i=blockIdx.x,c=threadIdx.x,lane=c%32;
    const int begin=bound(g.ip[i],g.e),end=bound(g.ip[i+1],g.e);
    if(begin>=end)return;
    activation_grad(data,i,c,dz);
    __syncthreads();
    const auto a=pack(project(data,dz,c));
    constexpr int strip_size = Tiled ? 32 : 8;
    for(int base=begin;base<end;base+=strip_size){
        int count=min(strip_size,end-base);
        auto strip=load(g,r,base+lane,base+count);
        #pragma unroll 1
        for(int k=0;k<count;++k){
            auto v=broadcast(strip,k);
            if(unsigned(v.j)<unsigned(g.n)){
                const Factors f=lookup<64,true,Shared>(r,v.u.w,c,v.e,g.points);
                float sum=edge<false>(read_x<Body,C>(data.x,v.j,c),data.dx,v.j,c,v.u,a,f);
                if constexpr(Tiled) tile.put(k,c,v.e,sum);
                else if(lane<4) atomicAdd(reinterpret_cast<float*>(g.grad+v.e)+lane,sum);
            } else if constexpr(Tiled) {
                if(c==0) tile.ids[k]=-1;
            }
        }
        if constexpr(Tiled) {
            __syncthreads();
            tile.flush(g.grad,count);
            if(end-base>strip_size) __syncthreads();
        }
    }
}

#include "grouped_backward.cuh"
}
} // namespace

// Configure once, before capture. Eight rows fit the ordinary shared-memory
// budget. Larger problems may opt in to a 92 KiB tile on suitable devices.
int configure_body_groups(int width,int n,int capacity) {
    using namespace dense;
    if(n<(width==32 ? 4096 : 768) || capacity<18*n ||
       capacity>=ColumnTile<8>::edge_limit) return 0;
    if(n<(width==32 ? 65536 : 16384) || capacity>=ColumnTile<16>::edge_limit) return 8;
    int device,bytes;
    auto error=cudaGetDevice(&device);
    if(error==cudaSuccess)
        error=cudaDeviceGetAttribute(&bytes,cudaDevAttrMaxSharedMemoryPerBlockOptin,device);
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    constexpr int required=16*sizeof(SharedRow<64>);
    if(bytes<required)return 8;
    auto configure=[](auto kernel) {
        return cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    16*sizeof(SharedRow<64>));
    };
    if(width==64) {
        error=configure(grouped_vjp<64,16>);
        if(error==cudaSuccess) error=configure(grouped_vjp<64,16,false,true>);
    }
    else {
        error=configure(grouped_vjp<32,16,true>);
        if(error==cudaSuccess) error=configure(grouped_vjp<32,16,false>);
        if(error==cudaSuccess) error=configure(grouped_vjp<32,16,true,true>);
        if(error==cudaSuccess) error=configure(grouped_vjp<32,16,false,true>);
    }
    if(error==cudaErrorInvalidValue || error==cudaErrorNotSupported) {
        cudaGetLastError();
        return 8;
    }
    if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return 16;
}

bool body64_backward(const Geometry& g, const Radial& r, const Layer& layer,
                  const float* const* x, const float* const* z,
                  const float* const* state, float* const* dx, cudaStream_t stream,
                  const float4* packed,int group_size,bool symmetric) {
    using namespace dense;
    if(g.c!=64 || (g.e<16*g.n && !g.points))return false;
    if(g.n<1 || g.e<0 || !r.table || r.origin<1 || r.scale<0 ||
       (!r.scale && r.origin!=g.e) || r.power<0 || r.power>16 ||
       !(0.f<=r.start && r.start<r.cutoff && double(r.scale)*r.cutoff<=r.origin))
        throw std::invalid_argument("Unexpected dense geometry or radial metadata");
    for(int a=0;a<3;++a) {
        const auto& f=layer.projection[a].forward;
        const auto& b=layer.projection[a].reverse;
        if(f.n!=C || f.k!=(a?4:3)*C || b.n!=f.k || b.k!=f.n ||
           !f.w || b.bias || !x[a] || !z[a] || !state[a] || !dx[a] ||
           (a && (!layer.gate_weight[a] || !layer.gate_bias[a])))
            throw std::invalid_argument("Unexpected dense projection or gate");
        // A compensated VJP has different arithmetic. Never silently mix it
        // with this strictly FP32 path.
        if(b.hi)return false;
    }
    const LayerData p{{x[0],x[1],x[2]},{z[0],z[1],z[2]},{state[0],state[1],state[2]},
                   {layer.projection[0].forward.w,layer.projection[1].forward.w,layer.projection[2].forward.w},
                   {dx[0],dx[1],dx[2]},layer.gate_weight[1],layer.gate_bias[1],
                   layer.gate_weight[2],layer.gate_bias[2],packed};
    for(int a=0,count=1;a<3;++a,count*=3)
        if(cudaMemsetAsync(dx[a],0,sizeof(float)*size_t(g.n)*C*count,stream)!=cudaSuccess)
            throw std::runtime_error("Cannot initialize dense feature adjoints");
    if(group_size==16 && symmetric) launch_group<C,16,false,true>(g,r,p,stream);
    else if(group_size==8 && symmetric) launch_group<C,8,false,true>(g,r,p,stream);
    else if(group_size==16)launch_group<C,16>(g,r,p,stream);
    else if(group_size==8)launch_group<C,8>(g,r,p,stream);
    else if(g.e<16*g.n)body_vjp<true,true><<<g.n,C,0,stream>>>(g,r,p);
    else if(g.points)pipelined_vjp<<<g.n,C,0,stream>>>(g,r,p);
    else body_vjp<false><<<g.n,C,0,stream>>>(g,r,p);
    const auto error=cudaPeekAtLastError();
    if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));
    return true;
}

// A direct low-level caller has not handed over the reverse CSR for reuse.
bool dense_message_backward(const Geometry& g, const Radial& r, const Layer& layer,
                  const float* const* x, const float* const* z,
                  const float* const* state, float* const* dx, cudaStream_t stream,
                  const float4* packed) {
    return body64_backward(g,r,layer,x,z,state,dx,stream,packed,0);
}
