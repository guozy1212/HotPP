// Included in grouped_forward. Four centers share eight warps. Each warp
// handles one vector or tensor row for 32 channels across all centers.
// The scalar dot products still use the original FP32 transposed weights.
#pragma once
namespace tc64 {
struct Padded : Row { float pad[8]; };
static_assert(4*sizeof(Padded)<=48*1024);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
struct Split {
    unsigned hi,lo;
    __device__ __forceinline__ Split(float2 x) {
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(hi) : "f"(x.y),"f"(x.x));
        const float a=x.x-__uint_as_float(hi<<16),b=x.y-__uint_as_float(hi&0xffff0000);
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(lo) : "f"(b),"f"(a));
    }
};

struct Fragment {
    float d[4];
    __device__ __forceinline__ void mma(unsigned a,unsigned b,unsigned c,unsigned e,
                                        unsigned x,unsigned y) {
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
    }
    __device__ __forceinline__ void update(Fragment& low,const Split* a,uint4 h) {
        low.mma(a[0].lo,a[1].lo,a[2].lo,a[3].lo,h.x,h.y);
        low.mma(a[0].hi,a[1].hi,a[2].hi,a[3].hi,h.z,h.w);
        mma(a[0].hi,a[1].hi,a[2].hi,a[3].hi,h.x,h.y);
    }
};

// A 16x8 output tile spans twelve useful rows (three Cartesian components
// for four centers). Duplicate the last component into the four idle rows.
template<int P,bool NextLayer>
__device__ __forceinline__ void multiply(const Padded* rows,const uint4* w,
                                         Fragment* acc,Fragment* low) {
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,idx=lane/4,rank=warp/2;
    const auto& m=rows[idx%4];
    constexpr int paths=NextLayer ? 1 : 4;
    int r[2];
    #pragma unroll
    for(int t=0;t<2;t++) {
        const int comp=t==0 ? idx/4 : 2;
        if constexpr(NextLayer) r[t]=1+rank*3+comp;
        else r[t]=rank ? entry<P>(rank-1,comp) : 1+comp*4+P;
    }
    #pragma unroll 2
    for(int k=0;k<C;k+=16) {
        const int x=k+2*(lane%4);
        const auto item=[&](int row,int d) {
            return *reinterpret_cast<const float2*>(m.v[r[row]]+x+d);
        };
        const Split a[]={item(0,0),item(1,0),item(0,8),item(1,8)};
        #pragma unroll
        for(int t=0;t<4;t++) {
            const int offset=(((warp%2)*4+t)*paths*4+P*4+k/16)*32+lane;
            acc[t].update(low[t],a,__ldg(w+offset));
        }
    }
}

template<int P>
__device__ __forceinline__ void scalar_dot(const Row& m,const float* w,int c,float& v) {
    constexpr int offset=P==1 ? 0 : 2;
    #pragma unroll 8
    for(int k=0;k<C;k++) {
        float x;
        if constexpr(P==0) x=m.v[0][k];
        else x=m.v[19+offset][k]+m.v[31+offset][k]+m.v[43+offset][k];
        v=__fmaf_rn(x,__ldg(w+(P*C+k)*C+c),v);
    }
}

template<bool NextLayer>
__device__ __forceinline__ void transform(Padded* rows,const float* scalar,
                                          const Body64Weights& weights) {
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,idx=lane/4,rank=warp/2;
    const int center=threadIdx.x/C,c=threadIdx.x%C;
    const auto* w=NextLayer ? weights.channel[rank!=0] : weights.projection[rank!=0];
    Fragment acc[4]={},low[4]={};
    float v=0.f;
    scalar_dot<0>(rows[center],scalar,c,v);
    if constexpr(!NextLayer) {
        scalar_dot<1>(rows[center],scalar,c,v);
        scalar_dot<2>(rows[center],scalar,c,v);
    }
    multiply<0,NextLayer>(rows,w,acc,low);
    if constexpr(!NextLayer) {
        multiply<1,false>(rows,w,acc,low);
        multiply<2,false>(rows,w,acc,low);
        multiply<3,false>(rows,w,acc,low);
    }
    // Keep both diagonal traces and shared symmetric paths alive until
    // every warp has read them. Store into distinct vector and 202 slots.
    __syncthreads();
    #pragma unroll
    for(int t=0;t<4;t++) {
        const int col=(warp%2)*32+8*t+2*(lane%4);
        #pragma unroll
        for(int i=0;i<2;i++) {
            if(i==1 && idx>=4) continue;
            const int comp=i==0 ? idx/4 : 2;
            const int out=NextLayer ? 1+3*rank+comp : rank ? tensor(rank-1,comp)+1 : 1+4*comp;
            *reinterpret_cast<float2*>(rows[idx%4].v[out]+col)=
                make_float2(acc[t].d[2*i]+low[t].d[2*i],acc[t].d[2*i+1]+low[t].d[2*i+1]);
        }
    }
    rows[center].v[0][c]=v;
    __syncthreads();
}
#endif

// Precompute high and residual pairs in B-fragment order. One uint4
// contains four input weights. The source model remains unchanged.
template<int Paths>
__global__ void pack_weights(uint4* out,const float* src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int id=blockIdx.x*128+threadIdx.x;
    const int row=(id%(Paths*128))/32;
    const int k=row*16+2*(id%4),n=(id/(Paths*128))*8+(id%32)/4;
    const float* v=src+n*Paths*C+k;
    const Split a(*reinterpret_cast<const float2*>(v)),b(*reinterpret_cast<const float2*>(v+8));
    out[id]=make_uint4(a.hi,b.hi,a.lo,b.lo);
#elif defined(__CUDA_ARCH__)
    asm volatile("trap;");
#endif
}

template<bool Cross,bool Sym=false>
__global__ void body_tc(Geometry g,Radial r,Data d,Next next,const Body64Weights* weights) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ Padded rows[4];
    const int atom=threadIdx.x/C,c=threadIdx.x%C,i=blockIdx.x*4+atom;
    const int slot=(c%32)/8,col=(c/32*8+c%8)*4;
    accumulate_row<false,Sym>(g,r,d.x,min(i,g.n-1),rows[atom]);
    __syncthreads();
    transform<false>(rows,d.wt.s,*weights);
    Activated v;
    if(i<g.n) v=project<true>(rows[atom],d,i,c,col,slot,!Cross || !next.end);
    if constexpr(Cross) {
        __syncthreads();
        if(i<g.n) {
            rows[atom].v[0][c]=v.scalar;
            #pragma unroll
            for(int p=0;p<3;p++) put(rows[atom].v[1+3*slot+p]+col,v.a[p]);
        }
        __syncthreads();
        transform<true>(rows,next.wt.s,*weights);
        if(i<g.n) channels<true>(rows[atom],next,i,c,col,slot);
    }
#elif defined(__CUDA_ARCH__)
    asm volatile("trap;");
#endif
}
} // namespace tc64
