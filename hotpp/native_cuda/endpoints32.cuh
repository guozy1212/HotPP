// Shared inline radial tables only. A warp owns one entire CSR row,
// traversed by center for Start and by source for End.
#pragma once
namespace endpoints32 {
constexpr int C=32, Warps=4;

template<bool Last,bool Reverse,bool Fused=false>
__global__ void rows(Geometry g,Radial r,Input x,Input dy,Output out,Input wt={}) {
    const int warp=threadIdx.x/C,c=threadIdx.x%C;
    const int row=blockIdx.x*Warps+warp;
    if(row>=g.n) return;
    const int* ptr=Last?g.jp:g.ip;
    const int first=bound(ptr[row],g.e),end=bound(ptr[row+1],g.e);
    // End reads all channels from its own source row. In reverse this
    // row may be overwritten in place, but only after the last edge.
    endpoints::Pairing h;
    if constexpr(Last || Reverse) h=endpoints::read<C>(Last?x:dy,row,c);
    float total[10]={};
    __shared__ endpoints::Edge edges[Warps][C];
    __shared__ float sums[Reverse?Warps:1][C][4];
    for(int base=first;base<end;) {
        const int count=min(C,end-base);
        const auto local=endpoints::load<Last,C>(g,r,base+c,end);
        edges[warp][c]=local;
        float4 grad={};
        if constexpr(Reverse && !Last) {
            if(local.other>=0) grad=g.grad[local.e];
        }
        __syncwarp();
        #pragma unroll 1
        for(int k=0;k<count;k++) {
            const auto m=edges[warp][k];
            if(m.other<0) continue;
            if constexpr(Reverse) {
                const auto v=endpoints::pull<Last,C>(h,Last?dy:x,m,r,c,total);
                const float sum=dense::reduce4(v.x,v.y,v.z,v.w,c);
                if(c<4) sums[warp][k][c]=sum;
            } else {
                const auto f=endpoints::factors<false,C>(r,m,c);
                const float u[3]={m.x,m.y,m.z};
                if constexpr(Last) {
                    float q[3];
                    endpoints::mul(h,u,q);
                    float* dst=out.s+size_t(m.other)*3*C+c;
                    atomicAdd(dst,h.s*f.f[0]);
                    atomicAdd(dst+C,dot3(h.v,u)*f.f[1]);
                    atomicAdd(dst+2*C,(.5f*dot3(q,u))*f.f[2]);
                } else {
                    const float s=__ldg(x.s+size_t(m.other)*C+c);
                    endpoints::moment(total,s*f.f[0],s*f.f[1],s*f.f[2],u);
                }
            }
        }
        __syncwarp();
        if constexpr(Reverse) {
            // Return the four reduced components to the lane that loaded
            // the edge. End initializes even retained out-of-cutoff edges.
            if(local.other>=0) {
                const float* s=sums[warp][c];
                add(grad,make_float4(s[0],s[1],s[2],s[3]));
                g.grad[local.e]=grad;
            } else if(Last && local.e>=0) {
                g.grad[local.e]=grad;
            }
        }
        base+=count;
    }
    if constexpr(Fused) {
        static_assert(Last && Reverse);
        __shared__ MomentChannels<C>::Row tmp[Warps];
        MomentChannels<C>::gemm(tmp[warp],c,total,wt.s,wt.v,wt.t);
        total[0]+=out.s[row*C+c];
    }
    if constexpr(Last==Reverse) endpoints::write<C>(out,row,c,total);
}

void launch(Geometry g,Radial r,int kind,Input x,Input dy,Output out,
            cudaStream_t stream,bool reverse) {
    const int blocks=(g.n+Warps-1)/Warps;
    if(reverse) {
        if(kind==End) rows<true,true><<<blocks,C*Warps,0,stream>>>(g,r,x,dy,out);
        else rows<false,true><<<blocks,C*Warps,0,stream>>>(g,r,x,dy,out);
    } else if(kind==End) {
        if(cudaMemsetAsync(out.s,0,sizeof(float)*size_t(g.n)*3*C,stream)!=cudaSuccess)
            throw std::runtime_error("Cannot clear endpoint scalar output");
        rows<true,false><<<blocks,C*Warps,0,stream>>>(g,r,x,dy,out);
    } else rows<false,false><<<blocks,C*Warps,0,stream>>>(g,r,x,dy,out);
}
} // namespace endpoints32
