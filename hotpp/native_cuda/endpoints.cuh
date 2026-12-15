// The first layer emits moments of rank 0, 1 and 2. The last layer
// contracts those moments with the same three angular basis functions.
// The orientation is always from the original center to the source.
#pragma once
namespace endpoints {
constexpr int C=64;
constexpr unsigned full=0xffffffffu;

struct Edge {
    int e, other, off;
    float x,y,z,t,env,slope;
};
// Every lane loads its own descriptor and knot from the current layer.
// An edge outside the cutoff still has an ID: End must zero its old grad.
template<bool BySource,int Width=C>
__device__ __forceinline__ Edge load(const Geometry& g,const Radial& r,int pos,int stop) {
    Edge a={};
    a.e=-1;
    a.other=-1;
    if(pos<stop) {
        const int e=BySource ? g.jo[pos] : g.edge_at(pos);
        if(unsigned(e)<unsigned(g.e)) {
            a.e=e;
            const int j=BySource ? g.i[e] : g.j[e];
            const float4 u=g.du[e];
            if(unsigned(j)<unsigned(g.n) && u.w>=0.f && u.w<r.cutoff) {
                const float d=u.w*r.scale;
                const int left=min(int(d),r.origin-1);
                const RadialPoint p=g.points[e];
                a={e,j,left*(3*Width),u.x,u.y,u.z,d-left,p.value,p.slope};
            }
        }
    }
    return a;
}
__device__ __forceinline__ Edge broadcast(Edge a,int k) {
    a.e=__shfl_sync(full,a.e,k);
    a.other=__shfl_sync(full,a.other,k);
    a.off=__shfl_sync(full,a.off,k);
    a.x=__shfl_sync(full,a.x,k);
    a.y=__shfl_sync(full,a.y,k);
    a.z=__shfl_sync(full,a.z,k);
    a.t=__shfl_sync(full,a.t,k);
    a.env=__shfl_sync(full,a.env,k);
    a.slope=__shfl_sync(full,a.slope,k);
    return a;
}
template<bool Grad,int Width=C>
__device__ __forceinline__ Factors factors(const Radial& r,Edge a,int c) {
    return cubic<Width,Grad>(r,reinterpret_cast<const float4*>(r.table)+a.off,c,a.t,
                         RadialPoint{a.env,a.slope});
}

// Scalar contractions depend on BOTH triangles of the full tensor.
// u^T T u = .5 u^T (T+T^T) u. Its gradient is (T+T^T)u.
// This reduction is used only on the endpoint scalar contraction.
struct Pairing {
    float s,v[3],xx,xy,xz,yy,yz,zz;
};
template<int Width=C>
__device__ __forceinline__ Pairing read(Input h,int row,int c) {
    const Features a=read_x<End,Width>(h,row,c);
    return {a.s,{a.v[0],a.v[1],a.v[2]},
            2.f*a.t[0][0],a.t[0][1]+a.t[1][0],a.t[0][2]+a.t[2][0],
            2.f*a.t[1][1],a.t[1][2]+a.t[2][1],2.f*a.t[2][2]};
}
__device__ __forceinline__ void mul(const Pairing& p,const float *u,float *v) {
    v[0]=p.xx*u[0]+p.xy*u[1]+p.xz*u[2];
    v[1]=p.xy*u[0]+p.yy*u[1]+p.yz*u[2];
    v[2]=p.xz*u[0]+p.yz*u[1]+p.zz*u[2];
}

// Start output and End feature adjoints are both (a, b*u, d*u*u^T).
// Use six distinct matrix sums and always scatter all nine components.
__device__ __forceinline__ void moment(float *v,float a,float b,float d,const float *u) {
    v[0]+=a;
    #pragma unroll
    for(int k=0;k<3;k++) {
        v[1+k]+=b*u[k];
        const float z=d*u[k];
        #pragma unroll
        for(int l=k;l<3;l++) v[dense_forward::upper(k,l)-9]+=z*u[l];
    }
}
template<int Width=C>
__device__ __forceinline__ void write(Output out,int i,int c,const float *v) {
    const size_t off=size_t(i)*Width;
    out.s[off+c]=v[0];
    #pragma unroll
    for(int k=0;k<3;k++) {
        out.v[off*3+k*Width+c]=v[1+k];
        #pragma unroll
        for(int l=0;l<3;l++) out.t[off*9+(3*k+l)*Width+c]=v[dense_forward::upper(k,l)-9];
    }
}

template<bool Last,int Parts>
__global__ void forward_edges(Geometry g,Radial r,Input x,Output y) {
    constexpr int D=10;
    const int i=blockIdx.x/2, lane=threadIdx.x%32, part=threadIdx.x/32;
    const int c=blockIdx.x%2*32+lane;
    const int *ptr=Last?g.jp:g.ip;
    const int first=bound(ptr[i],g.e),end=bound(ptr[i+1],g.e);
    Pairing local;
    if constexpr(Last) local=read(x,i,c);
    float v[D]={};
    for(int base=first+part;base<end;base+=32*Parts) {
        const auto strip=load<Last>(g,r,base+lane*Parts,end);
        const int count=min(32,(end-base+Parts-1)/Parts);
        #pragma unroll 1
        for(int k=0;k<count;k++) {
            const Edge m=broadcast(strip,k);
            if(m.other<0) continue;
            const auto f=factors<false>(r,m,c);
            const float u[3]={m.x,m.y,m.z};
            if constexpr(!Last) {
                const float s=__ldg(x.s+size_t(m.other)*C+c);
                moment(v,s*f.f[0],s*f.f[1],s*f.f[2],u);
            } else {
                float q[3];
                mul(local,u,q);
                float *dst=y.s+size_t(m.other)*3*C+c;
                atomicAdd(dst,local.s*f.f[0]);
                atomicAdd(dst+C,dot3(local.v,u)*f.f[1]);
                atomicAdd(dst+2*C,(.5f*dot3(q,u))*f.f[2]);
            }
        }
    }
    if constexpr(!Last) {
        if constexpr(Parts>1) {
            __shared__ float temp[Parts-1][D][32];
            if(part) {
                #pragma unroll
                for(int k=0;k<D;k++) temp[part-1][k][lane]=v[k];
            }
            __syncthreads();
            if(part) return;
            #pragma unroll
            for(int p=0;p<Parts-1;p++)
                #pragma unroll
                for(int k=0;k<D;k++) v[k]+=temp[p][k][lane];
        }
        write(y,i,c,v);
    }
}

// Both endpoint VJPs pair a scalar, a vector and a quadratic form with
// the three radial functions. The fixed row is the feature source (End)
// or the center with incoming output derivatives (Start).
template<bool Last,int Width=C>
__device__ __forceinline__ float4 pull(const Pairing& h,Input remote,Edge m,
                                       const Radial& r,int c,float *dx) {
    const size_t off=size_t(m.other)*Width;
    const float *base=remote.s+(Last?3*off:off)+c;
    const float a=__ldg(base);
    const float b=Last?__ldg(base+Width):a;
    const float d=Last?__ldg(base+2*Width):a;
    const auto f=factors<true,Width>(r,m,c);
    const float u[3]={m.x,m.y,m.z};
    float q[3];
    mul(h,u,q);
    const float bv=b*f.f[1],dt=d*f.f[2];
    if constexpr(Last) moment(dx,a*f.f[0],bv,dt,u);
    const float dr=(h.s*a)*f.df[0]+(dot3(h.v,u)*b)*f.df[1]+
                   ((.5f*dot3(q,u))*d)*f.df[2];
    return make_float4(bv*h.v[0]+dt*q[0],bv*h.v[1]+dt*q[1],
                       bv*h.v[2]+dt*q[2],dr);
}

// Each warp covers all 64 channels in two passes. The last layer owns
// the first write to grad, including zeroes for retained cutoff edges.
template<bool Last,int Parts>
__global__ void vjp(Geometry g,Radial r,Input fixed,Input remote,Output out) {
    constexpr int L=2;
    const int row=blockIdx.x,lane=threadIdx.x%32,c=lane;
    const int part=threadIdx.x/32;
    const int *ptr=Last?g.jp:g.ip;
    const int first=bound(ptr[row],g.e),end=bound(ptr[row+1],g.e);
    if(first>=end) {
        if constexpr(Last) {
            if(part==0) {
                const float zero[10]={};
                #pragma unroll
                for(int l=0;l<L;l++) write(out,row,c+32*l,zero);
            }
        }
        return;
    }
    Pairing h[L];
    float total[L][10]={};
    #pragma unroll
    for(int l=0;l<L;l++) h[l]=read(fixed,row,c+32*l);
    for(int base=first;base<end;base+=32) {
        const int count=min(32,end-base);
        const Edge strip=load<Last>(g,r,base+part+lane*Parts,base+count);
        #pragma unroll 1
        for(int k=part;k<count;k+=Parts) {
            const auto m=broadcast(strip,k/Parts);
            if(m.other<0) {
                if constexpr(Last) {
                    if(m.e>=0 && lane==0) g.grad[m.e]=make_float4(0.f,0.f,0.f,0.f);
                }
                continue;
            }
            auto a=pull<Last>(h[0],remote,m,r,c,total[0]);
            add(a,pull<Last>(h[1],remote,m,r,c+32,total[1]));
            const float sum=dense::reduce4(a.x,a.y,a.z,a.w,lane);
            if(lane<4) {
                float *dst=reinterpret_cast<float*>(g.grad+m.e)+lane;
                if constexpr(Last) *dst=sum;
                else *dst+=sum;
            }
        }
    }
    __shared__ float temp[(Parts>1 && Last)?Parts-1:1][10][C];
    if constexpr(Last && Parts>1) {
        if(part) {
            #pragma unroll
            for(int l=0;l<L;l++) {
                #pragma unroll
                for(int k=0;k<10;k++) temp[part-1][k][c+32*l]=total[l][k];
            }
        }
    }
    if constexpr(Last && Parts>1) __syncthreads();
    if constexpr(Last) {
        if(part) return;
        #pragma unroll
        for(int l=0;l<L;l++) {
            #pragma unroll
            for(int p=0;p<Parts-1;p++) {
                #pragma unroll
                for(int k=0;k<10;k++) total[l][k]+=temp[p][k][c+32*l];
            }
            write(out,row,c+32*l,total[l]);
        }
    }
}


template<int Parts>
void launch(const Geometry& g,const Radial& r,int kind,Input x,Input dy,Output y,
            cudaStream_t stream,bool reverse) {
    const bool last=kind==End;
    if (reverse) {
        if (last) vjp<true,Parts><<<g.n,32*Parts,0,stream>>>(g,r,x,dy,y);
        else vjp<false,Parts><<<g.n,32*Parts,0,stream>>>(g,r,dy,x,y);
    } else if (last) {
        if(cudaMemsetAsync(y.s,0,sizeof(float)*size_t(g.n)*3*C,stream)!=cudaSuccess)
            throw std::runtime_error("Cannot clear endpoint scalar output");
        forward_edges<true,Parts><<<2*g.n,32*Parts,0,stream>>>(g,r,x,y);
    } else {
        forward_edges<false,Parts><<<2*g.n,32*Parts,0,stream>>>(g,r,x,y);
    }
}
} // namespace endpoints
