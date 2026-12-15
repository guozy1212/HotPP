// Included inside dense. Each warp handles 32 channels of a contiguous
// strip of edges for nearby centers.
#pragma once

template<int Width,bool Sym=false>
__device__ __forceinline__ void scatter_features(Output out,int j,int c,const Features& d) {
    const size_t base=size_t(j)*Width;
    atomicAdd(out.s+base+c,d.s);
    #pragma unroll
    for(int k=0;k<3;++k) {
        atomicAdd(out.v+3*base+k*Width+c,d.v[k]);
        #pragma unroll
        for(int b=0;b<3;++b)
            if(!Sym || b>=k) atomicAdd(out.t+9*base+(3*k+b)*Width+c,d.t[k][b]);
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

template<int Width>
union alignas(16) SharedRow {
    GateAdjoint<Width> dz;
    SharedProjection projection;
};
static_assert(sizeof(SharedRow<32>)==sizeof(SharedRow<64>));
static_assert(sizeof(SharedRow<64>)==46*32*sizeof(float) && sizeof(SharedRow<64>)*8<=48*1024);

template<int Width,int G,bool Sym>
__device__ __forceinline__ void accumulate_groups(Geometry g,Radial r,LayerData p,SharedRow<Width>* row,int from,int to,int first,int last,int warp,int lane,int c) {
    // build_columns places edges with the same source next to each other
    // inside each hash segment. Split the flat member list evenly between
    // warps. A run split at a warp or strip boundary is still safe because
    // feature scatters are atomic. Each directed edge is visited once.
    using Tile=ColumnTile<G>;
    const int stride=(to-from+G-1)/G;
    const int stop=min(to,from+(warp+1)*stride);
    const auto* table=reinterpret_cast<const float4*>(r.table);
    for(int base=from+warp*stride;base<stop;base+=32) {
        const int live=min(stop-base,32);
        int source=-1;
        unsigned member=0;
        float4 u={};
        RadialPoint point={};
        if(lane<live) {
            member=__ldg(g.jo+base+lane);
            const unsigned edge_id=member&(Tile::edge_limit-1);
            if((member>>Tile::edge_bits)<unsigned(last-first) && edge_id<unsigned(g.e)) {
                const float4 v=__ldg(g.du+edge_id);
                const int j=__ldg(g.j+edge_id);
                if(unsigned(j)<unsigned(g.n) && v.w>0.f && v.w<r.cutoff) {
                    u=make_float4(v.x,v.y,v.z,v.w*r.scale);
                    point=g.points[edge_id];
                    source=j;
                }
            }
        }
        const int after=__shfl_down_sync(full,source,1);
        unsigned ends=__ballot_sync(full,lane<live && (lane+1==live || after!=source));
        int k=0;
        #pragma unroll 1
        while(ends) {
            const int end=__ffs(ends);
            ends&=ends-1;
            const int j=__shfl_sync(full,source,k);
            if(j>=0) {
                const Features x=read_x<Body,Width,Sym>(p.x,j,c);
                Features dx={};
                #pragma unroll 1
                for(;k<end;++k) {
                    const float scaled=__shfl_sync(full,u.w,k);
                    const int idx=min(int(scaled),r.origin-1);
                    const unsigned item=__shfl_sync(full,member,k);
                    const int owner=item>>Tile::edge_bits;
                    const auto cf=read_coefficients<Width>(table+size_t(idx)*3*Width,c);
                    const auto a=row[owner].projection.get(lane);
                    const float4 dir=make_float4(__shfl_sync(full,u.x,k),__shfl_sync(full,u.y,k),
                                                 __shfl_sync(full,u.z,k),scaled-idx);
                    const RadialPoint gate{__shfl_sync(full,point.value,k),__shfl_sync(full,point.slope,k)};
                    const auto f=evaluate_cubic<true>(r,cf,dir.w,gate);
                    const int id=item&(Tile::edge_limit-1);
                    const float sum=edge<true,Sym>(x,p.dx,j,c,dir,a,f,&dx);
                    if(lane<4)atomicAdd(reinterpret_cast<float*>(g.grad+id)+lane,sum);
                }
                scatter_features<Width,Sym>(p.dx,j,c,dx);
            }
            k=end;
        }
    }
}

// Each block owns G centers and 32 channels. The second half of a
// 64-channel projection needs the same gate gradients as the first half.
template<int Width, int G, bool Packed=false,bool Sym=false>
__global__ void __launch_bounds__(32*G,16/G) grouped_vjp(Geometry g,Radial r,DataFor<Width> p) {
    constexpr int halves=Width/32;
    extern __shared__ float4 storage[];
    auto* row=reinterpret_cast<SharedRow<Width>*>(storage);
    const int first=(blockIdx.x/halves)*G, last=min(first+G,g.n);
    const int warp=threadIdx.x/32,lane=threadIdx.x&31;
    const int c=32*(blockIdx.x%halves)+lane;
    const int from=bound(g.ip[first],g.e),to=bound(g.ip[last],g.e);
    const int i=first+warp;
    if(to<=from) {
        // An empty center group may still have received feature adjoints
        // as sources of other groups. Its residual must be updated as well.
        if constexpr(Width==32) {
            if(i<last && p.pending.s) {
                float carried[13]={};
                propagate(p,i,lane,row[warp].dz,carried);
            }
        }
        return;
    }
    if(i<last) {
        activation_grad(p,i,lane,row[warp].dz);
        if constexpr(Width==64) activation_grad(p,i,lane+32,row[warp].dz);
        __syncwarp(full);
        Compact a;
        if constexpr(Width==64) a=pack(project(p,row[warp].dz,c));
        else a=pack(project_impl<Packed>(p,row[warp].dz,c));
        __syncwarp(full);
        if constexpr(Sym) {
            a.z[0][1]+=a.z[1][0]; a.z[0][2]+=a.z[2][0]; a.z[1][2]+=a.z[2][1];
        }
        row[warp].projection.put(lane,a);
    }
    __syncthreads();
    accumulate_groups<Width,G,Sym>(g,r,p,row,from,to,first,last,warp,lane,c);
}

template<int Width, int G, bool Packed=false,bool Sym=false>
void launch_group(Geometry g,Radial r,DataFor<Width> p,cudaStream_t stream) {
    constexpr int bytes=G*sizeof(SharedRow<Width>);
    const int blocks=(Width/32)*((g.n-1)/G+1);
    grouped_vjp<Width,G,Packed,Sym><<<blocks,32*G,bytes,stream>>>(g,r,p);
}
