// Included inside dense. Each block processes one half of the channels
// for eight nearby centers. Each warp then owns one neighbor's edge range.
#pragma once

__device__ __forceinline__ void scatter_features(Output out,int j,int c,const Features& d) {
    const size_t base=size_t(j)*C;
    atomicAdd(out.s+base+c,d.s);
    #pragma unroll
    for(int k=0;k<3;++k) {
        atomicAdd(out.v+3*base+k*C+c,d.v[k]);
        #pragma unroll
        for(int b=0;b<3;++b)
            atomicAdd(out.t+9*base+(3*k+b)*C+c,d.t[k][b]);
    }
}

// One shared instruction per four FP32 coefficients. Each group of eight
// adjacent lanes spans the 32 banks exactly once. The last two components
// use a separate float2 to keep eight rows strictly below 48 KiB.
struct alignas(16) SharedProjection {
    float4 planes[11][32];
    float2 pair[32];

    __device__ __forceinline__ void put(int lane,const Compact& a) {
        pair[lane]=make_float2(a.a,a.r00);
        planes[0][lane]=make_float4(a.r01,a.r02,a.r11,a.r12);
        planes[1][lane]=make_float4(a.r22,a.l[0],a.l[1],a.l[2]);
        #pragma unroll
        for(int j=0;j<3;++j) {
            planes[2+3*j][lane]=make_float4(a.m[j],a.w[j][0],a.w[j][1],a.w[j][2]);
            planes[3+3*j][lane]=make_float4(a.n[j],a.h[j][0],a.h[j][1],a.h[j][2]);
            planes[4+3*j][lane]=make_float4(a.o[j],a.z[j][0],a.z[j][1],a.z[j][2]);
        }
    }

    __device__ __forceinline__ Compact get(int lane) const {
        const float2 ar=pair[lane];
        const float4 r=planes[0][lane],l=planes[1][lane];
        Compact a;
        a.a=ar.x; a.r00=ar.y;
        a.r01=r.x; a.r02=r.y; a.r11=r.z; a.r12=r.w; a.r22=l.x;
        a.l[0]=l.y; a.l[1]=l.z; a.l[2]=l.w;
        #pragma unroll
        for(int j=0;j<3;++j) {
            const float4 w=planes[2+3*j][lane];
            const float4 h=planes[3+3*j][lane];
            const float4 z=planes[4+3*j][lane];
            a.m[j]=w.x; a.w[j][0]=w.y; a.w[j][1]=w.z; a.w[j][2]=w.w;
            a.n[j]=h.x; a.h[j][0]=h.y; a.h[j][1]=h.z; a.h[j][2]=h.w;
            a.o[j]=z.x; a.z[j][0]=z.y; a.z[j][1]=z.z; a.z[j][2]=z.w;
        }
        return a;
    }
};

union alignas(16) SharedRow {
    GateGrad dz;
    SharedProjection projection;
};
static_assert(sizeof(SharedRow)==46*32*sizeof(float) && sizeof(SharedRow)*8<=48*1024);

__global__ void grouped_vjp(Geometry g,Radial r,LayerData p) {
    constexpr int G=Geometry::centers;
    __shared__ SharedRow row[G];
    const int group=blockIdx.x>>1, first=group*G, last=min(first+G,g.n);
    const int warp=threadIdx.x/32,lane=threadIdx.x&31;
    const int c=32*(blockIdx.x&1)+lane;
    const int from=bound(g.ip[first],g.e),to=bound(g.ip[last],g.e);
    if(to<=from)return;
    const int count=bound(g.groups[group],to-from);
    if(count==0)return;

    const int i=first+warp;
    if(i<last) {
        activation_grad(p,i,lane,row[warp].dz);
        activation_grad(p,i,lane+32,row[warp].dz);
        __syncwarp(full);
        const auto a=pack(project(p,row[warp].dz,c));
        __syncwarp(full);
        row[warp].projection.put(lane,a);
    }
    __syncthreads();

    // Each warp can address any member by index, without waiting on the
    // preceding edge. Other center tiles may still touch this source.
    #pragma unroll 1
    for(int q=warp;q<count;q+=G) {
        const int2 range=__ldg(g.ranges+from+q);
        const int start=range.x, size=(range.y&(Geometry::segment-1))+1;
        const int j=range.y>>Geometry::segment_bits;
        if(start<from || start>to-size || unsigned(j)>=unsigned(g.n))continue;
        const Features x=read_x<Body,C>(p.x,j,c);
        Features dx={};
        bool touched=false;
        // Expose the next member load without replicating an entire group.
        #pragma unroll 2
        for(int step=0;step<size;++step) {
            const int2 member=__ldg(g.members+start+step);
            const int i=member.x, e=member.y;
            if(unsigned(i-first)>=unsigned(last-first) || unsigned(e)>=unsigned(g.e))continue;
            const float4 u=__ldg(g.du+e);
            if(!(u.w>0.f && u.w<r.cutoff))continue;
            const auto a=row[i-first].projection.get(lane);
            const Factors f=lookup<C,true,true>(r,u.w,c,e,g.points);
            const float sum=edge<true>(x,p.dx,j,c,u,a,f,&dx);
            if(lane<4)atomicAdd(reinterpret_cast<float*>(g.grad+e)+lane,sum);
            touched=true;
        }
        if(touched)scatter_features(p.dx,j,c,dx);
    }
}
