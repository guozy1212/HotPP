#pragma once
// A channel matrix acts identically on all components within one rank.
// Both directions of Start and the End pullback use the same ten
// independent entries: 1 scalar, 3 vector and 6 symmetric tensor entries.
template<int C>
struct MomentChannels {
    struct Row { float s[C]; float4 a[C],b[C]; float d[C]; };
    static __device__ __forceinline__ void gemm(Row& row,int c,float* v,
                                                  const float* s,const float* u,const float* t) {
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
            const float w0=s[pos];
            const float w1=u[pos];
            const float w2=t[pos];
            const auto a=row.a[k],b=row.b[k];
            v[0]+=row.s[k]*w0;
            v[1]+=a.x*w1; v[2]+=a.y*w1; v[3]+=a.z*w1;
            v[4]+=a.w*w2; v[5]+=b.x*w2; v[6]+=b.y*w2;
            v[7]+=b.z*w2; v[8]+=b.w*w2; v[9]+=row.d[k]*w2;
        }
        if constexpr(C==32) __syncwarp(); else __syncthreads();
    }
};
