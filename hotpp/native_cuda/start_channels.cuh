#pragma once
// One 32- or 64-thread group owns an atom across the Start projection, activation and
// next channel product. The scalar, vector and symmetric tensor occupy
// 1+3+6 components between the two products, in both directions.
namespace start_channels {
struct Job {
    float *x,*z,*state;
    const float *dx,*w,*bias,*next,*shift,*gain,*offset;
};
struct Args { Job job[3]; };
// At width 64 the two warps must exchange their channel halves.
// A single atom per block keeps all threads on the same barriers.
template<int C>
struct Operators {
    static constexpr int W=C==32?4:1;
    struct Row { float s[C]; float4 a[C],b[C]; float d[C]; };
    template<bool Second>
    static __device__ __forceinline__ void gemm(Row& row,const Args& p,int c,float* v) {
        const auto &s=p.job[0],&u=p.job[1],&t=p.job[2];
        row.s[c]=v[0];
        row.a[c]=make_float4(v[1],v[2],v[3],v[4]);
        row.b[c]=make_float4(v[5],v[6],v[7],v[8]);
        row.d[c]=v[9];
        if constexpr(C==32) __syncwarp(); else __syncthreads();
        #pragma unroll
        for(int i=0;i<10;++i)v[i]=0.f;
        #pragma unroll 4
        for(int k=0;k<C;++k) {
            const int pos=k*C+c;
            const float w0=(Second?s.next:s.w)[pos];
            const float w1=(Second?u.next:u.w)[pos];
            const float w2=(Second?t.next:t.w)[pos];
            const auto a=row.a[k],b=row.b[k];
            v[0]+=row.s[k]*w0;
            v[1]+=a.x*w1; v[2]+=a.y*w1; v[3]+=a.z*w1;
            v[4]+=a.w*w2; v[5]+=b.x*w2; v[6]+=b.y*w2;
            v[7]+=b.z*w2; v[8]+=b.w*w2; v[9]+=row.d[k]*w2;
        }
        if constexpr(C==32) __syncwarp(); else __syncthreads();
    }
    template<bool Back,int P>
    static __device__ __forceinline__ void load(float *v,const Job& j,int i,int c) {
        #pragma unroll
        for(int k=0;k<P;++k) {
            if(P==9 && k/3>k%3)continue;
            const int pos=(i*P+k)*C+c,off=P==9?channels64::expand9(k):k;
            if constexpr(Back) {
                v[off]=j.dx[pos];
                if(P==9 && k/3<k%3)v[off]+=j.dx[(i*P+3*(k%3)+k/3)*C+c];
            } else v[off]=j.x[pos];
        }
    }
    // z has nine physical tensor entries, so each off-diagonal is
    // counted twice in the gate norm. Incoming gradients are summed over
    // tied entries, including the residual. The dot product then uses six
    // entries once, and the norm derivative doubles off-diagonals.
    template<bool Back,int P>
    static __device__ __forceinline__ void gate(float *v,const Job& j,int i,int c) {
        constexpr int R=P==9?6:P;
        float z[R],norm=0.f,dot=0.f;
        const float bias=j.bias?j.bias[c]:0.f;
        #pragma unroll
        for(int k=0;k<P;++k) {
            const int pos=(i*P+k)*C+c,b=P==9?channels64::expand9(k):k;
            if constexpr(Back) {
                z[b]=j.z[pos];
                v[b]+=j.state[pos];
            } else {
                z[b]=v[b]+bias;
                if(j.z)j.z[pos]=z[b];
            }
            norm+=z[b]*z[b];
        }
        if constexpr(Back) {
            #pragma unroll
            for(int k=0;k<R;++k)dot+=v[k]*z[k];
        }
        const float w=P>1?j.gain[c]:0.f;
        const float a=1.f/(1.f+expf(-(P>1?w*norm+j.offset[c]:z[0])));
        const float scale=2.f*w*(dot*a*(1.f-a));
        #pragma unroll
        for(int k=0;k<R;++k) {
            if constexpr(Back) {
                const float factor=P==9 && channels64::select6(k)%4?2.f:1.f;
                v[k]=P>1?a*v[k]+(factor*scale)*z[k]:v[k]*(a*(1.f+z[k]*(1.f-a)));
            } else v[k]=a*z[k]+(P>1?0.f:j.state[i*C+c]);
        }
        if constexpr(!Back) {
            #pragma unroll
            for(int k=0;k<P;++k)
                j.state[(i*P+k)*C+c]=v[P==9?channels64::expand9(k):k];
        }
    }
    // The Start endpoint VJP sums both triangles. Pass the entire
    // folded derivative in the upper triangle with zeros below it.
    template<bool Back,int P>
    static __device__ __forceinline__ void store(float *v,const Job& j,int i,int c) {
        const float bias=j.shift?j.shift[c]:0.f;
        #pragma unroll
        for(int k=0;k<P;++k) {
            const int off=P==9?channels64::expand9(k):k;
            j.x[(i*P+k)*C+c]=Back && P==9 && k/3>k%3?0.f:v[off]+bias;
        }
    }
};
template<int C,bool Back>
__global__ void chain(int n,Args p) {
    using Op=Operators<C>;
    constexpr int W=Op::W;
    __shared__ typename Op::Row rows[W];
    const int c=threadIdx.x%C,warp=threadIdx.x/C,i=blockIdx.x*W+warp;
    if(i>=n)return;
    float v[10];
    Op::template load<Back,1>(v+0,p.job[0],i,c);
    Op::template load<Back,3>(v+1,p.job[1],i,c);
    Op::template load<Back,9>(v+4,p.job[2],i,c);
    Op::template gemm<false>(rows[warp],p,c,v);
    Op::template gate<Back,1>(v+0,p.job[0],i,c);
    Op::template gate<Back,3>(v+1,p.job[1],i,c);
    Op::template gate<Back,9>(v+4,p.job[2],i,c);
    Op::template gemm<true>(rows[warp],p,c,v);
    Op::template store<Back,1>(v+0,p.job[0],i,c);
    Op::template store<Back,3>(v+1,p.job[1],i,c);
    Op::template store<Back,9>(v+4,p.job[2],i,c);
}
template<int C>
inline bool supported(const Layer& a,const Layer& b) {
    for(int q=0;q<3;++q)
        if(!channels64::ready<C>(a.projection[q]) || !channels64::ready<C>(b.channel[q]) ||
            a.projection[q].reverse.bias || b.channel[q].reverse.bias ||
            (q && (!a.gate_weight[q] || !a.gate_bias[q])))return false;
    return true;
}
template<int C,bool Back>
inline void run(int n,const Layer& a,const Layer& b,float** x,float** z,float** state,float** dx,cudaStream_t stream) {
    Args p{};
    for(int q=0;q<3;++q) {
        const auto& j=a.projection[q];
        const auto& k=b.channel[q];
        p.job[q]={x[q],z?z[q]:nullptr,state[q],dx?dx[q]:nullptr,
                  Back?k.forward.w:j.reverse.w,Back?nullptr:j.forward.bias,
                  Back?j.forward.w:k.reverse.w,Back?nullptr:k.forward.bias,
                  q?a.gate_weight[q]:nullptr,q?a.gate_bias[q]:nullptr};
    }
    constexpr int W=Operators<C>::W;
    chain<C,Back><<<(n-1)/W+1,C*W,0,stream>>>(n,p);
}
}
