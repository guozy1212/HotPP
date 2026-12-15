// Both projection schedules share per-center messages and gates.
#pragma once
namespace {
namespace body32_fwd {
using grouped_forward::Data;
using grouped_forward::Next;
using grouped_forward::Pack;
using grouped_forward::take;
using grouped_forward::put;
using grouped_forward::read_four;
using grouped_forward::sigmoid;
constexpr int C=32, warps=2;
constexpr unsigned mask=0xffffffffu;

// Only the first body following a symmetric Start projection can
// reuse both triangles of the input. The scalar v.u and (T u).u
// paths are traces of the corresponding outer products. Thus 43
// accumulators suffice. Expand to the usual 51 before projection.
// Groups 0..3 hold the vector and the three distinct rows of the tensor.
struct alignas(16) Row { float a[51][C]; };

template<bool Sym>
__device__ __forceinline__ void messages(const Geometry& g,const Radial& r,
                                         Input x,int i,int c,Row& row) {
    const unsigned first=bound(g.ip[i],g.e), stop=bound(g.ip[i+1],g.e);
    float a[51]={};
    for(unsigned base=first;base<stop;base+=C) {
        // Fetch an entire strip before the channel loop. Inactive and
        // out-of-cutoff edges have no initialized radial point.
        int j=-1, left=0;
        float t=0.f, env=0.f;
        float4 d={};
        if(base+c<stop) {
            const int e=g.io[base+c];
            if(unsigned(e)<unsigned(g.e)) {
                d=g.du[e];
                const int src=g.j[e];
                if(unsigned(src)<unsigned(g.n) && d.w>=0.f && d.w<r.cutoff) {
                    j=src;
                    const float scaled=d.w*r.scale;
                    left=min(int(scaled),r.origin-1);
                    t=scaled-left;
                    env=g.points[e].value;
                }
            }
        }
        const int count=min(32u,stop-base);
        #pragma unroll 1
        for(int k=0;k<count;k++) {
            const int src=__shfl_sync(mask,j,k);
            if(src<0) continue;
            const int interval=__shfl_sync(mask,left,k);
            const auto* table=reinterpret_cast<const float4*>(r.table)+interval*(3*C);
            const auto coeff=read_coefficients<C>(table,c);
            const auto h=read_x<Body,C,Sym>(x,src,c);
            const float u[3]={__shfl_sync(mask,d.x,k),__shfl_sync(mask,d.y,k),
                              __shfl_sync(mask,d.z,k)};
            const auto f=evaluate_cubic<false>(r,coeff,__shfl_sync(mask,t,k),
                                                {__shfl_sync(mask,env,k),0.f});
            const float p=dot3(h.v,u);
            float q[3];
            a[0]+=h.s*f.f[0];
            if constexpr(!Sym) a[1]+=p*f.f[1];
            #pragma unroll
            for(int m=0;m<3;m++) {
                q[m]=dot3(h.t[m],u);
                float* v=a+3+4*m;
                v[0]+=h.s*f.f[1]*u[m];
                v[1]+=h.v[m]*f.f[0];
                v[2]+=p*f.f[2]*u[m];
                v[3]+=q[m]*f.f[1];
                #pragma unroll
                for(int b=0;b<3;b++) {
                    float* z=a+15+4*(3*m+b);
                    if(!Sym || m<=b) z[0]+=h.s*f.f[2]*u[m]*u[b];
                    z[1]+=h.v[m]*f.f[1]*u[b];
                    if(!Sym || m<=b) z[2]+=h.t[m][b]*f.f[0];
                    z[3]+=q[m]*f.f[2]*u[b];
                }
            }
            if constexpr(!Sym) a[2]+=dot3(q,u)*f.f[2];
        }
    }
    if constexpr(Sym) {
        a[1]=a[16]+a[32]+a[48];
        a[2]=a[18]+a[34]+a[50];
        #pragma unroll
        for(int m=1;m<3;++m) {
            #pragma unroll
            for(int b=0;b<m;++b) {
                a[15+4*(3*m+b)]=a[15+4*(3*b+m)];
                a[17+4*(3*m+b)]=a[17+4*(3*b+m)];
            }
        }
    }
    #pragma unroll
    for(int k=0;k<51;k++) row.a[k][c]=a[k];
    __syncwarp();
}

struct Result { float s; Pack v[3]; };

// All lanes compute one scalar channel. Each octet computes a 3 x 32
// matrix, sharing each weight across its three Cartesian components.
// Use the same layout with only one path for the next channel map.
template<int Paths,int Scalars>
__device__ __forceinline__ Result transform(const Row& row,Input wt,Input bias,
                                            int c,int group,int col) {
    Result y={};
    const float* w=group?wt.t:wt.v;
    const float* b=group?bias.t:bias.v;
    #pragma unroll
    for(int p=0;p<Paths;p++) {
        #pragma unroll 2
        for(int base=0;base<C;base+=4) {
            Pack weights[4],v[3],s;
            float sw[4];
            #pragma unroll
            for(int k=0;k<4;k++) {
                const int offset=(p*C+base+k)*C;
                weights[k]=read_four(w,offset+col);
                if(p<Scalars) sw[k]=__ldg(wt.s+offset+c);
            }
            if(p<Scalars) s=take(row.a[p]+base);
            #pragma unroll
            for(int m=0;m<3;m++) v[m]=take(row.a[Scalars+(3*group+m)*Paths+p]+base);
            #pragma unroll
            for(int k=0;k<4;k++) {
                if(p<Scalars) y.s=__fmaf_rn(s.f[k],sw[k],y.s);
                #pragma unroll
                for(int m=0;m<3;m++) {
                    #pragma unroll
                    for(int u=0;u<4;u++)
                        y.v[m].f[u]=__fmaf_rn(v[m].f[k],weights[k].f[u],y.v[m].f[u]);
                }
            }
        }
    }
    if(bias.s) y.s+=bias.s[c];
    if(b) {
        const auto add=read_four(b,col);
        #pragma unroll
        for(int m=0;m<3;m++) {
            #pragma unroll
            for(int u=0;u<4;u++) y.v[m].f[u]+=add.f[u];
        }
    }
    return y;
}

__device__ __forceinline__ void activate_row(const Data& d,const Next& next,Result& y,
                                              int i,int c,int group,int col,int offset) {
    float* z=group?d.z.t:d.z.v;
    float* state=(group?d.state.t:d.state.v)+offset;
    if(d.z.s) d.z.s[i*C+c]=y.s;
    y.s=__fmaf_rn(sigmoid(y.s),y.s,d.state.s[i*C+c]);
    d.state.s[i*C+c]=y.s;
    const auto w=read_four(group?d.tw:d.vw,col), b=read_four(group?d.tb:d.vb,col);
    Pack old[3];
    #pragma unroll
    for(int m=0;m<3;m++) {
        old[m]=take(state+m*C);
        if(z) put(z+offset+m*C,y.v[m]);
    }
    #pragma unroll
    for(int u=0;u<4;u++) {
        float vn=0.f,tn=0.f;
        #pragma unroll
        for(int m=0;m<3;m++) vn=__fmaf_rn(y.v[m].f[u],y.v[m].f[u],vn);
        #pragma unroll
        for(int a=1;a<=3;a++) {
            #pragma unroll
            for(int m=0;m<3;m++) {
                const float h=__shfl_sync(mask,y.v[m].f[u],a*8+c%8);
                tn=__fmaf_rn(h,h,tn);
            }
        }
        const float gate=sigmoid(__fmaf_rn(group?tn:vn,w.f[u],b.f[u]));
        #pragma unroll
        for(int m=0;m<3;m++) y.v[m].f[u]=__fmaf_rn(gate,y.v[m].f[u],old[m].f[u]);
    }
    if(!next.end) {
        #pragma unroll
        for(int m=0;m<3;m++) put(state+m*C,y.v[m]);
    }
}

template<bool Sym>
__global__ void body(Geometry g,Radial r,Data d,Next next) {
    __shared__ Row rows[warps];
    const int warp=threadIdx.x/C, i=blockIdx.x*warps+warp;
    if(i>=g.n) return;
    const int c=threadIdx.x%C, group=c/8, col=4*(c%8);
    Row& row=rows[warp];
    messages<Sym>(g,r,d.x,i,c,row);
    auto y=transform<4,3>(row,d.wt,d.bias,c,group,col);
    const int offset=(group?9*i+3*(group-1):3*i)*C+col;
    activate_row(d,next,y,i,c,group,col,offset);
    if(!next.x.s) return;
    // The terminal layer needs higher ranks only through this transform.
    // Protect both reuse of the message buffer and the ensuing warp reads.
    __syncwarp();
    row.a[0][c]=y.s;
    #pragma unroll
    for(int m=0;m<3;m++) put(row.a[1+group*3+m]+col,y.v[m]);
    __syncwarp();
    const auto out=transform<1,1>(row,next.wt,next.bias,c,group,col);
    next.x.s[i*C+c]=out.s;
    float* dst=(group?next.x.t:next.x.v)+offset;
    #pragma unroll
    for(int m=0;m<3;m++) put(dst+m*C,out.v[m]);
}

#include "body32_tensor.cuh"

inline bool supported(const Pair& pair,int width) {
    const auto& f=pair.forward;
    const auto& b=pair.reverse;
    return f.k==width && f.n==C && b.k==C && b.n==width &&
           f.w && b.w && !f.hi && !b.hi && !b.bias &&
           grouped_forward::aligned(b.w) && grouped_forward::aligned(f.bias);
}
} // namespace body32_fwd
} // namespace

bool body32_tc_supported() {
    // New hardware can JIT an older virtual architecture. Check the
    // actual kernel image before entering graph capture.
    cudaFuncAttributes attr{};
    const auto status=cudaFuncGetAttributes(&attr,body32_fwd::body_tc<false>);
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    return attr.ptxVersion>=80 && attr.binaryVersion>=80;
}

bool body32_forward(const Geometry& g,const Radial& r,const Layer& layer,
                    const float* const* x,float* const* z,float* const* state,
                    const Layer& after,float* const* next_x,bool end,
                    bool& prepared,cudaStream_t stream,bool symmetric,bool tensor_cores) {
    using namespace body32_fwd;
    using grouped_forward::aligned;
    prepared=false;
    if(g.c!=C || !g.points || !g.ip || !g.io || !g.du || !g.j ||
       g.n<1 || g.n>INT32_MAX/(9*C) || g.e<1 || !x || !state ||
       !r.table || !aligned(r.table) || r.scale<=0 || r.origin<1 ||
       r.origin>INT32_MAX/(3*C) || r.power<0 || r.power>16 ||
       !(r.start>=0.f && r.start<r.cutoff && double(r.scale)*r.cutoff<=r.origin)) return false;
    bool cross=next_x!=nullptr;
    for(int q=0;q<3;q++) {
        if(!supported(layer.projection[q],(q?4:3)*C) ||
           (q && (!layer.gate_weight[q] || !aligned(layer.gate_weight[q]) ||
                  !layer.gate_bias[q] || !aligned(layer.gate_bias[q]))) ||
           !x[q] || !state[q] || !aligned(state[q]) || state[q]==x[q] ||
           (z && (!z[q] || !aligned(z[q]) || z[q]==state[q] || z[q]==x[q]))) return false;
        if(cross && (!supported(after.channel[q],C) || !next_x[q] ||
                     !aligned(next_x[q]) || next_x[q]==x[q] ||
                     next_x[q]==state[q] || (z && next_x[q]==z[q]))) cross=false;
    }
    // MMA reads the original [output,path,input] weights.
    auto weights=[tensor_cores](const Pair* p) -> Input {
        if(tensor_cores) return {p[0].forward.w,p[1].forward.w,p[2].forward.w};
        return {p[0].reverse.w,p[1].reverse.w,p[2].reverse.w};
    };
    const auto* p=layer.projection;
    const Data d{{x[0],x[1],x[2]},
                 weights(p),
                 {p[0].forward.bias,p[1].forward.bias,p[2].forward.bias},
                 z?Output{z[0],z[1],z[2]}:Output{}, {state[0],state[1],state[2]},
                 layer.gate_weight[1],layer.gate_bias[1],layer.gate_weight[2],layer.gate_bias[2]};
    Next next{};
    if(cross) {
        const auto* a=after.channel;
        next.wt=weights(a);
        next.bias={a[0].forward.bias,a[1].forward.bias,a[2].forward.bias};
        next.x={next_x[0],next_x[1],next_x[2]};
        next.end=end;
    }
    if(tensor_cores) {
        const int blocks=(g.n-1)/tc_warps+1;
        if(symmetric) body_tc<true><<<blocks,tc_warps*C,0,stream>>>(g,r,d,next);
        else body_tc<false><<<blocks,tc_warps*C,0,stream>>>(g,r,d,next);
    } else {
        const int blocks=(g.n-1)/warps+1;
        if(symmetric) body32_fwd::body<true><<<blocks,warps*C,0,stream>>>(g,r,d,next);
        else body32_fwd::body<false><<<blocks,warps*C,0,stream>>>(g,r,d,next);
    }
    const auto status=cudaPeekAtLastError();
    if(status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    prepared=cross;
    return true;
}
