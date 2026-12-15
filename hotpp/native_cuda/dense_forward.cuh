// Dense 64-channel body messages. The 022 path uses symmetry of u (x) u.
// The 202 path can also reuse the upper triangle when the preceding
// fused Start projection explicitly constructed a symmetric tensor.
#pragma once
namespace dense_forward {
constexpr int C=64;
constexpr unsigned all=0xffffffffu;

struct Edge {
    float x, y, z, t, env;
    int source, offset;
};

__device__ __forceinline__ Edge read_edge(const Geometry& g, const Radial& r,
                                          unsigned pos, unsigned stop) {
    Edge a={};
    a.source=-1;
    if (pos < stop) {
        const int e=g.io[pos];
        if (unsigned(e)<unsigned(g.e)) {
            const int j=g.j[e];
            const float4 v=g.du[e];
            // Guard g.points as well: entries outside cutoff are not populated.
            if (unsigned(j)<unsigned(g.n) && v.w>=0.f && v.w<r.cutoff) {
                const float d=v.w*r.scale;
                const int left=min(int(d),r.origin-1);
                a={v.x,v.y,v.z,d-left,g.points[e].value,j,left*(3*C)};
            }
        }
    }
    return a;
}

__device__ __forceinline__ Edge broadcast(Edge a, int src) {
    a.source=__shfl_sync(all,a.source,src);
    a.offset=__shfl_sync(all,a.offset,src);
    a.t=__shfl_sync(all,a.t,src);
    a.env=__shfl_sync(all,a.env,src);
    a.x=__shfl_sync(all,a.x,src);
    a.y=__shfl_sync(all,a.y,src);
    a.z=__shfl_sync(all,a.z,src);
    return a;
}

struct Values {
    Features h;
    float4 poly[3];
};
template<bool Sym=false>
__device__ __forceinline__ Values read_values(Input x, const Radial& r, int c, Edge m) {
    Values a;
    const float4 *p=reinterpret_cast<const float4*>(r.table)+m.offset+c;
    #pragma unroll
    for(int k=0;k<3;k++) a.poly[k]=__ldg(p+k*C);
    a.h=read_x<Body,C,Sym>(x,m.source,c);
    return a;
}

// Slots 0,1:12,13:18,19:45 are 000, all vectors, upper 022 and
// full 112/202/222. All reductions accumulate in FP32.
__host__ __device__ constexpr int upper(int a,int b) {
    const int row=a<b?a:b, col=a<b?b:a;
    return 13+(row==0?0:row==1?2:3)+col;
}
__host__ __device__ constexpr int tensor(int a,int b) { return 19+3*(3*a+b); }

template<bool Sym=false>
__device__ __forceinline__ void accumulate(float *v, const Edge& m, const Values& a) {
    float f[3];
    #pragma unroll
    for(int k=0;k<3;k++) {
        const float4 s=a.poly[k];
        f[k]=(s.x+m.t*(s.y+m.t*(s.z+m.t*s.w)))*m.env;
    }
    const Features& h=a.h;
    const float u[3]={m.x,m.y,m.z};
    v[0]+=h.s*f[0];
    const float p=dot3(h.v,u);
    const float s1=h.s*f[1], s2=h.s*f[2], p2=p*f[2];
    float q[3];
    #pragma unroll
    for(int k=0;k<3;k++) {
        q[k]=dot3(h.t[k],u);
        v[1+4*k]+=s1*u[k];
        v[2+4*k]+=h.v[k]*f[0];
        v[3+4*k]+=p2*u[k];
        v[4+4*k]+=q[k]*f[1];
        const float s2k=s2*u[k], v1=h.v[k]*f[1], q2=q[k]*f[2];
        #pragma unroll
        for(int b=0;b<3;b++) {
            if(k<=b) v[upper(k,b)]+=s2k*u[b];
            const int z=tensor(k,b);
            v[z]+=v1*u[b];
            if(!Sym || k<=b) v[z+1]+=h.t[k][b]*f[0];
            v[z+2]+=q2*u[b];
        }
    }
}

__device__ __forceinline__ void finish(Output y,int i,int c,const float *v) {
    const size_t base=size_t(i)*C;
    y.s[base*3+c]=v[0];
    // trace(f1 v (x) u)=f1(v.u), trace(f2 (T u) (x) u)=f2((T u).u).
    y.s[base*3+C+c]=v[tensor(0,0)]+v[tensor(1,1)]+v[tensor(2,2)];
    y.s[base*3+2*C+c]=v[tensor(0,0)+2]+v[tensor(1,1)+2]+v[tensor(2,2)+2];
    #pragma unroll
    for(int k=0;k<12;k++) y.v[base*12+k*C+c]=v[1+k];
    #pragma unroll
    for(int k=0;k<3;k++) {
        #pragma unroll
        for(int b=0;b<3;b++) {
            float *m=y.t+base*36+(3*k+b)*4*C+c;
            m[0]=v[upper(k,b)];
            m[C]=v[tensor(k,b)];
            m[2*C]=v[tensor(k,b)+1];
            m[3*C]=v[tensor(k,b)+2];
        }
    }
}

// Two blocks split the 64 channels of a center. Four warps accumulate
// disjoint subsets of its neighbors, then reduce their 46 independent sums.
__global__ void body(Geometry g,Radial r,Input x,Output y) {
    constexpr int D=46;
    const int lane=threadIdx.x%32, w=threadIdx.x/32;
    const int i=blockIdx.x/2;
    const int c=blockIdx.x%2*32+lane;
    const unsigned begin=bound(g.ip[i],g.e), stop=bound(g.ip[i+1],g.e);
    float v[D]={};
    for(unsigned base=begin+w;base<stop;base+=128) {
        const Edge packed=read_edge(g,r,base+lane*4,stop);
        const unsigned count=min(32u,(stop-base+3)/4);
        #pragma unroll 1
        for(unsigned k=0;k<count;k++) {
            const Edge m=broadcast(packed,k);
            if(m.source>=0) accumulate(v,m,read_values(x,r,c,m));
        }
    }
    __shared__ float scratch[2][D][32];
    #pragma unroll
    for(int step=2;step;step/=2) {
        if(w>=step && w<2*step) {
            #pragma unroll
            for(int k=0;k<D;k++) scratch[w-step][k][lane]=v[k];
        }
        __syncthreads();
        if(w<step) {
            #pragma unroll
            for(int k=0;k<D;k++) v[k]+=scratch[w][k][lane];
        }
        if(step==2) __syncthreads();
    }
    if(w==0) finish(y,i,c,v);
}
} // namespace dense_forward
