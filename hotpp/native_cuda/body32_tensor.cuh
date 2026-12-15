// Included in body32_fwd. Five warps alternate between one center per
// warp (messages and gates) and one component group per warp (matrices).
#pragma once

constexpr int tc_warps=5;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
namespace tc32 {

// Separate FP32 accumulation keeps the two cross terms from rounding
// away in the leading product. Only the low-low product is dropped.
struct Split {
    unsigned hi,lo;
    __device__ __forceinline__ Split(float x) {
        asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(hi) : "f"(x));
        const float residual=x-__uint_as_float(hi);
        asm("cvt.rna.tf32.f32 %0,%1;" : "=r"(lo) : "f"(residual));
    }
};

struct Fragment {
    float d[4];
    __device__ __forceinline__ void mma(unsigned a,unsigned b,unsigned c,unsigned e,
                                        unsigned x,unsigned y) {
        asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
            : "r"(a),"r"(b),"r"(c),"r"(e),"r"(x),"r"(y));
    }
    __device__ __forceinline__ void update(Fragment& low,const Split* a,Split x,Split y) {
        low.mma(a[0].lo,a[1].lo,a[2].lo,a[3].lo,x.hi,y.hi);
        low.mma(a[0].hi,a[1].hi,a[2].hi,a[3].hi,x.lo,y.lo);
        mma(a[0].hi,a[1].hi,a[2].hi,a[3].hi,x.hi,y.hi);
    }
};

// Warp 0 projects five scalar rows. Each remaining warp owns 3 components
// for all five centers, padding its sixteenth row with a duplicate. Each
// group replaces its first path in place after reading every input path.
template<int Paths,int Scalars>
__device__ __forceinline__ void project(Row* rows,Input weights,Input bias,int warp,int c) {
    const float* w=warp==0 ? weights.s : warp==1 ? weights.v : weights.t;
    const float* b=warp==0 ? bias.s : warp==1 ? bias.v : bias.t;
    const int paths=warp ? Paths : Scalars;
    const int idx=c/4,lane=c%4;
    float (*a[2])[C];
    #pragma unroll
    for(int i=0;i<2;i++) {
        const int r=min(idx+8*i,14);
        const int base=warp ? Scalars+(3*(warp-1)+r/tc_warps)*Paths : 0;
        a[i]=rows[r%tc_warps].a+base;
    }
    Fragment acc[4]={},low[4]={};
    #pragma unroll 2
    for(int k=0;k<paths*C;k+=8) {
        const int p=k/C,j=k%C+lane;
        const Split x[]={a[0][p][j],a[1][p][j],a[0][p][j+4],a[1][p][j+4]};
        #pragma unroll
        for(int t=0;t<4;t++) {
            const float* ptr=w+(idx+8*t)*paths*C+k+lane;
            acc[t].update(low[t],x,ptr[0],ptr[4]);
        }
    }
    __syncwarp();
    #pragma unroll
    for(int t=0;t<4;t++) {
        const int col=8*t+2*lane;
        const float2 add=b ? *reinterpret_cast<const float2*>(b+col) : float2{};
        #pragma unroll
        for(int i=0;i<2;i++) {
            if(idx+8*i<(warp ? 15 : 5))
                *reinterpret_cast<float2*>(a[i][0]+col)=
                    make_float2(acc[t].d[i*2]+low[t].d[i*2]+add.x,
                                acc[t].d[i*2+1]+low[t].d[i*2+1]+add.y);
        }
    }
}

} // namespace tc32
#endif

template<bool Sym>
__global__ void body_tc(Geometry g,Radial r,Data d,Next next) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ Row rows[tc_warps];
    const int warp=threadIdx.x/C,i=blockIdx.x*tc_warps+warp;
    const int c=threadIdx.x%C,group=c/8,col=4*(c%8);
    Row& row=rows[warp];
    // All warps reach the barriers. Only live centers can access state.
    messages<Sym>(g,r,d.x,min(g.n-1,i),c,row);
    __syncthreads();
    tc32::project<4,3>(rows,d.wt,d.bias,warp,c);
    __syncthreads();
    const int offset=(group ? 9*i+3*(group-1) : 3*i)*C+col;
    if(i<g.n) {
        Result y;
        y.s=row.a[0][c];
        #pragma unroll
        for(int m=0;m<3;m++) y.v[m]=take(row.a[3+4*(3*group+m)]+col);
        activate_row(d,next,y,i,c,group,col,offset);
        if(next.x.s) {
            __syncwarp();
            row.a[0][c]=y.s;
            #pragma unroll
            for(int m=0;m<3;m++) put(row.a[1+group*3+m]+col,y.v[m]);
        }
    }
    if(!next.x.s) return;
    __syncthreads();
    tc32::project<1,1>(rows,next.wt,next.bias,warp,c);
    __syncthreads();
    if(i>=g.n) return;
    next.x.s[i*C+c]=row.a[0][c];
    float* dst=(group ? next.x.t : next.x.v)+offset;
    #pragma unroll
    for(int m=0;m<3;m++) put(dst+m*C,take(row.a[1+group*3+m]+col));
#elif defined(__CUDA_ARCH__)
    // Dispatch verifies the virtual architecture before graph construction.
    asm volatile("trap;");
#endif
}
