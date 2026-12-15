#include <type_traits>
// Frozen rank-0/1/2 messages. Channel is the innermost index everywhere.
// Forward and reverse read the current CSR and distance directly. Neither
// an edge-by-channel workspace nor a saved angular product is needed.
#include "engine.h"
#include "moment_channels.cuh"
#include <stdexcept>

namespace {
enum Kind { Start, Body, End };

template<class T> struct Ranks { T *s, *v, *t; };
using Input = Ranks<const float>;
using Output = Ranks<float>;
struct Features { float s, v[3], t[3][3]; };
struct Factors { float f[3], df[3]; };

// Rows use the original directed edge numbers in both traversals.
__device__ __forceinline__ int bound(int index, int count) {
    return min(max(index, 0), count);
}

struct Coefficients { float4 data[3]; };

template<int C>
__device__ __forceinline__ Coefficients read_coefficients(const float4* row,int c) {
    Coefficients coeff;
    #pragma unroll
    for(int k=0;k<3;k++) coeff.data[k]=__ldg(row+k*C+c);
    return coeff;
}

template<bool Derivative>
__device__ __forceinline__ Factors evaluate_cubic(const Radial& r,const Coefficients& coeff,
                                                  float t,RadialPoint point) {
    Factors a = {};
    #pragma unroll
    for(int k=0;k<3;k++) {
        const float4 v=coeff.data[k];
        const float value=v.x+t*(v.y+t*(v.z+t*v.w));
        a.f[k]=value*point.value;
        if constexpr (Derivative) {
            const float slope=(v.y+t*(2.f*v.z+t*3.f*v.w))*r.scale;
            a.df[k]=slope*point.value+value*point.slope;
        }
    }
    return a;
}

template<int C, bool Derivative>
__device__ __forceinline__ Factors cubic(const Radial& r,const float4* row,int c,
                                         float t,RadialPoint point) {
    return evaluate_cubic<Derivative>(r,read_coefficients<C>(row,c),t,point);
}

template<int C, bool Derivative, bool Shared>
__device__ __forceinline__ Factors lookup(const Radial& r, float d, int c, int edge,
                                         const RadialPoint* points) {
    if constexpr (Shared) {
        const RadialPoint point=points[edge];
        const float scaled=d*r.scale;
        const int left=min(int(scaled), r.origin-1);
        const float t=scaled-left;
        const auto* row=reinterpret_cast<const float4*>(r.table)+size_t(left)*3*C;
        return cubic<C,Derivative>(r,row,c,t,point);
    }
    if (r.scale == 0) {
        Factors a;
        const float* values=r.table+size_t(edge)*3*C+c;
        #pragma unroll
        for(int k=0;k<3;k++) {
            a.f[k]=values[k*C];
            if constexpr (Derivative) a.df[k]=values[size_t(r.origin)*3*C+k*C];
        }
        return a;
    }
    const float x = d * r.scale;
    const int left = min(int(x), r.origin - 1);
    const float t = x - left;
    // Last row stores the isolated Bessel value and derivative at d = 0.
    const float *base = r.table + size_t(d == 0.f ? r.origin : left) * (12*C) + c;
    float env, slope = 0.f;
    if (r.power) {
        const float u = d / r.cutoff, s = 1.f - u;
        float poly = 0.f, up = 1.f;
        for (int k = r.power; k > 0; --k) {
            poly = poly*u + .5f*k*(k+1);
            if constexpr (Derivative) {
                if (k > 1) up *= u;
            }
        }
        env = s*s*s*poly;
        if constexpr (Derivative) {
            const int p = r.power;
            slope = (-.5f*p*(p+1)*(p+2) / r.cutoff) * up*s*s;
        }
    } else {
        const float omega = 3.14159265358979323846f / (r.cutoff - r.start);
        const float phase = fmaxf(d - r.start, 0.f) * omega;
        env = .5f * (cosf(phase) + 1.f);
        if constexpr (Derivative) slope = -.5f * omega * sinf(phase);
    }
    Factors a = {};
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const float f0 = base[k*C], f1 = base[(k+3)*C];
        const float f2 = base[(k+6)*C], f3 = base[(k+9)*C];
        const float value = f0 + t*(f1 + t*(f2 + t*f3));
        a.f[k] = value * env;
        if constexpr (Derivative) {
            const float dv = (f1 + t*(2.f*f2 + t*3.f*f3)) * r.scale;
            a.df[k] = dv * env + value * slope;
        }
    }
    return a;
}

template<Kind K, int C,bool Sym=false>
__device__ __forceinline__ Features read_x(Input x, int j, int c) {
    Features h = {};
    const size_t base = size_t(j)*C;
    h.s = x.s[base + c];
    if constexpr (K != Start) {
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            h.v[a] = x.v[3*base + a*C + c];
            #pragma unroll
            for (int b = 0; b < 3; ++b)
                h.t[a][b] = x.t[9*base + (Sym && a>b?3*b+a:3*a+b)*C + c];
        }
    }
    return h;
}

__device__ __forceinline__ float dot3(const float a[3], const float b[3]) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

template<int C, int Paths, int Parallel>
__device__ __forceinline__ void store_paths(float *dst, const float *acc, int i, int c) {
    float *row = dst + size_t(i)*Paths*C + c;
    #pragma unroll
    for (int p = 0; p < Paths; ++p) {
        float value = acc[p];
        if constexpr (Parallel == 2) {
            value += __shfl_down_sync(0xffffffffu, value, 16);
            if ((threadIdx.x & 16) == 0) row[p*C] = value;
        } else {
            row[p*C] = value;
        }
    }
}

// At low coordination the two half-warps can traverse alternating neighbors.
// The final half-warp exchange works even when the last tile is incomplete.
template<Kind K, int C, bool Shared, int Parallel>
__global__ void forward(Geometry g, Radial r, Input x, Output y) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = tid / (C*Parallel);
    if (i >= g.n) return;
    const int c = Parallel == 1 ? tid % C : ((tid / 32) * 16 + tid % 16) % C;
    const int part = Parallel == 1 ? 0 : (tid / 16) % 2;
    constexpr int S = K == Start ? 1 : 3;
    constexpr int P = K == Body ? 4 : 1;
    float scalar[S] = {}, vector[3*P] = {}, matrix[9*P] = {};
    const unsigned end = bound(g.ip[i+1], g.e);
    const unsigned begin = unsigned(bound(g.ip[i], g.e)) + part;
    int next = begin < end ? g.edge_at(begin) : 0;
    for (unsigned pos = begin; pos < end; pos += Parallel) {
        const int e = next;
        next = g.edge_at(min(pos+Parallel,end-1));
        if (unsigned(e) >= unsigned(g.e)) continue;
        const int j = g.j[e];
        const float4 geom = g.du[e];
        if (unsigned(j) >= unsigned(g.n) || !(geom.w >= 0.f && geom.w < r.cutoff)) continue;
        const float u[3] = {geom.x, geom.y, geom.z};
        const Factors f = lookup<C, false, Shared>(r, geom.w, c, e, g.points);
        const Features h = read_x<K, C>(x, j, c);
        scalar[0] += h.s*f.f[0];
        float p, q[3];
        if constexpr (K != Start) {
            p = dot3(h.v, u);
            #pragma unroll
            for (int a = 0; a < 3; ++a) q[a] = dot3(h.t[a], u);
            scalar[1] += p*f.f[1];
            scalar[2] += dot3(q, u)*f.f[2];
        }
        if constexpr (K != End) {
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                vector[a*P] += h.s*f.f[1]*u[a];
                if constexpr (K == Body) {
                    vector[4*a+1] += h.v[a]*f.f[0];
                    vector[4*a+2] += p*f.f[2]*u[a];
                    vector[4*a+3] += q[a]*f.f[1];
                }
                #pragma unroll
                for (int b = 0; b < 3; ++b) {
                    const int k = (3*a+b)*P;
                    matrix[k] += h.s*f.f[2]*u[a]*u[b];
                    if constexpr (K == Body) {
                        matrix[k+1] += h.v[a]*f.f[1]*u[b];
                        matrix[k+2] += h.t[a][b]*f.f[0];
                        matrix[k+3] += q[a]*f.f[2]*u[b];
                    }
                }
            }
        }
    }
    store_paths<C, S, Parallel>(y.s, scalar, i, c);
    if constexpr (K != End) {
        store_paths<C, 3*P, Parallel>(y.v, vector, i, c);
        store_paths<C, 9*P, Parallel>(y.t, matrix, i, c);
    }
}

// Cotangents in exactly the same path order as the forward outputs.
struct Adjoint {
    float a, b, d;                             // 000, 110, 220
    float l[3], m[3], n[3], o[3];             // 011, 101, 121, 211
    float r[3][3], w[3][3], z[3][3], h[3][3]; // 022, 112, 202, 222
};

template<Kind K, int C>
__device__ __forceinline__ Adjoint read_adj(Input dy, int i, int c) {
    Adjoint g = {};
    const size_t base = size_t(i)*C;
    g.a = dy.s[(K == Start ? base : 3*base) + c];
    if constexpr (K != Start) {
        g.b = dy.s[3*base+C+c];
        g.d = dy.s[3*base+2*C+c];
    }
    if constexpr (K != End) {
        constexpr int P = K == Body ? 4 : 1;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            const float *v = dy.v + (3*base + a*C)*P + c;
            g.l[a] = v[0];
            if constexpr (K == Body) {
                g.m[a] = v[C];
                g.n[a] = v[2*C];
                g.o[a] = v[3*C];
            }
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                const float *t = dy.t + (9*base + (3*a+b)*C)*P + c;
                g.r[a][b] = t[0];
                if constexpr (K == Body) {
                    g.w[a][b] = t[C];
                    g.z[a][b] = t[2*C];
                    g.h[a][b] = t[3*C];
                }
            }
        }
    }
    return g;
}

// Apply the transpose of the eleven contractions for one channel. p=v.u
// and q=T u are shared. The independent scalar 110 and 220 paths contribute
// b*f1 to dp and d*f2*u to dq, plus d*f2*q to the explicit direction term.
template<Kind K>
__device__ __forceinline__ float4 pullback(const Features& x, const Adjoint& g,
                                           const Factors& f, float4 geom, Features& dx) {
    const float u[3] = {geom.x, geom.y, geom.z};
    const float f0 = f.f[0], f1 = f.f[1], f2 = f.f[2];
    float df0 = g.a*x.s, df1 = 0.f, df2 = 0.f, du[3] = {};
    dx.s = f0*g.a;
    if constexpr (K != End) {
        const float lu = dot3(g.l, u);
        float ru[3];
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            ru[a] = dot3(g.r[a], u);
            const float rtu = g.r[0][a]*u[0] + g.r[1][a]*u[1] + g.r[2][a]*u[2];
            du[a] = x.s*(f1*g.l[a] + f2*(ru[a] + rtu));
        }
        const float uru = dot3(ru, u);
        df1 += x.s*lu;
        df2 += x.s*uru;
        dx.s += f1*lu + f2*uru;
    }
    if constexpr (K != Start) {
        const float p = dot3(x.v, u);
        float dp = g.b*f1, q[3], dq[3];
        df1 += g.b*p;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            q[a] = dot3(x.t[a], u);
            dq[a] = g.d*f2*u[a];
            du[a] += g.d*f2*q[a];
        }
        df2 += g.d*dot3(q, u);
        if constexpr (K == Body) {
            const float nu = dot3(g.n, u);
            dp += f2*nu;
            df2 += p*nu;
            #pragma unroll
            for (int a = 0; a < 3; ++a) {
                const float wu = dot3(g.w[a], u);
                const float hu = dot3(g.h[a], u);
                df0 += g.m[a]*x.v[a] + dot3(g.z[a], x.t[a]);
                df1 += x.v[a]*wu + g.o[a]*q[a];
                df2 += q[a]*hu;
                dq[a] += f1*g.o[a] + f2*hu;
                du[a] += f2*p*g.n[a];
                dx.v[a] = f0*g.m[a] + f1*wu;
                #pragma unroll
                for (int b = 0; b < 3; ++b)
                    du[b] += f1*x.v[a]*g.w[a][b] + f2*q[a]*g.h[a][b];
            }
        }
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            du[a] += dp*x.v[a];
            dx.v[a] = (K == Body ? dx.v[a] : 0.f) + dp*u[a];
            #pragma unroll
            for (int b = 0; b < 3; ++b) {
                // No symmetry assumption: the direction adjoint uses T^T.
                du[b] += dq[a]*x.t[a][b];
                dx.t[a][b] = (K == Body ? f0*g.z[a][b] : 0.f) + dq[a]*u[b];
            }
        }
    }
    return make_float4(du[0], du[1], du[2], df0*f.df[0] + df1*f.df[1] + df2*f.df[2]);
}

__device__ __forceinline__ void add(float4& dst, float4 b) {
    dst.x += b.x; dst.y += b.y; dst.z += b.z; dst.w += b.w;
}

template<int C>
__device__ __forceinline__ float4 sum_channels(float4 a, float4 *scratch, int c) {
    constexpr unsigned mask = C == 16 ? 0xffffu : 0xffffffffu;
    constexpr int width = C < 32 ? C : 32;
    #pragma unroll
    for (int d = width/2; d > 0; d /= 2) {
        a.x += __shfl_down_sync(mask, a.x, d, width);
        a.y += __shfl_down_sync(mask, a.y, d, width);
        a.z += __shfl_down_sync(mask, a.z, d, width);
        a.w += __shfl_down_sync(mask, a.w, d, width);
    }
    if constexpr (C > 32) {
        if ((c & 31) == 0) scratch[c/32] = a;
        __syncthreads();
        if (c == 0) {
            #pragma unroll
            for (int k = 1; k < C/32; ++k) add(a, scratch[k]);
        }
    }
    return a;
}

template<Kind K, int C, bool Shared, bool Center>
__global__ void backward(Geometry g, Radial r, Input x, Input dy, Output dx) {
    // Each block owns a single CSR row. Double-buffer the warp reductions so
    // the next row entry can be processed without a second barrier per edge.
    __shared__ float4 scratch[2][C > 32 ? C/32 : 1];
    const int row = blockIdx.x, c = threadIdx.x;
    const int *ptr = Center ? g.ip : g.jp;
    const int begin = bound(ptr[row], g.e), end = bound(ptr[row+1], g.e);
    Features xj, total = {};
    Adjoint gi;
    if constexpr (Center) gi = read_adj<K, C>(dy, row, c);
    else xj = read_x<K, C>(x, row, c);
    int buffer = 0;
    for (int pos = begin; pos < end; ++pos) {
        const int e = Center ? g.edge_at(pos) : g.jo[pos];
        if (unsigned(e) >= unsigned(g.e)) continue;
        const int other = Center ? g.j[e] : g.i[e];
        const float4 geom = g.du[e];
        if (unsigned(other) >= unsigned(g.n) || !(geom.w >= 0.f && geom.w < r.cutoff)) {
            if (K == End && c == 0) g.grad[e] = make_float4(0.f, 0.f, 0.f, 0.f);
            continue;
        }
        if constexpr (Center) xj = read_x<K, C>(x, other, c);
        else gi = read_adj<K, C>(dy, other, c);
        const Factors f = lookup<C, true, Shared>(r, geom.w, c, e, g.points);
        Features local;
        const float4 edge = pullback<K>(xj, gi, f, geom, local);
        if constexpr (K != Start) {
            if constexpr (Center) {
                const size_t base = size_t(other)*C;
                atomicAdd(dx.s + base+c, local.s);
                #pragma unroll
                for (int a = 0; a < 3; ++a) {
                    atomicAdd(dx.v + 3*base+a*C+c, local.v[a]);
                    #pragma unroll
                    for (int b = 0; b < 3; ++b)
                        atomicAdd(dx.t + 9*base+(3*a+b)*C+c, local.t[a][b]);
                }
            } else {
                total.s += local.s;
                #pragma unroll
                for (int a = 0; a < 3; ++a) {
                    total.v[a] += local.v[a];
                    #pragma unroll
                    for (int b = 0; b < 3; ++b) total.t[a][b] += local.t[a][b];
                }
            }
        }
        float4 sum = sum_channels<C>(edge, scratch[buffer], c);
        buffer ^= 1;
        if (c == 0) {
            if constexpr (K != End) add(sum, g.grad[e]);
            g.grad[e] = sum;
        }
    }
    if constexpr (K != Start && !Center) {
        const size_t base = size_t(row)*C;
        dx.s[base+c] = total.s;
        #pragma unroll
        for (int a = 0; a < 3; ++a) {
            dx.v[3*base+a*C+c] = total.v[a];
            #pragma unroll
            for (int b = 0; b < 3; ++b) dx.t[9*base+(3*a+b)*C+c] = total.t[a][b];
        }
    }
}

template<Kind K, int C, bool Shared, int Parallel = 1>
void run_forward(Geometry g, Radial r, Input x, Output y, cudaStream_t stream) {
    const int blocks = (g.n*C*Parallel + 127)/128;
    forward<K, C, Shared, Parallel><<<blocks, 128, 0, stream>>>(g, r, x, y);
}

#include "dense_forward.cuh"
} // namespace

#include "dense_backward.cuh"

namespace {
#include "endpoints.cuh"
#include "endpoints32.cuh"

template<int C, bool Shared=false>
void dispatch(Geometry g, Radial r, int kind, Input x, Input dy, Output out,
              cudaStream_t stream, bool reverse) {
    if constexpr (C==32 && Shared) {
        if(kind!=Body) {
            endpoints32::launch(g,r,kind,x,dy,out,stream,reverse);
            return;
        }
    }
    if constexpr (C==64 && Shared) {
        if (kind!=Body) {
            if(g.e<16*g.n) endpoints::launch<1>(g,r,kind,x,dy,out,stream,reverse);
            // At low atom counts, divide each dense row among more warps.
            else if(g.n<=256) endpoints::launch<8>(g,r,kind,x,dy,out,stream,reverse);
            else endpoints::launch<4>(g,r,kind,x,dy,out,stream,reverse);
            return;
        }
    }
    if (!reverse) {
        if (kind == Start) run_forward<Start, C, Shared>(g, r, x, out, stream);
        else if (kind == End) run_forward<End, C, Shared>(g, r, x, out, stream);
        else if (C == 64 && g.e < 16*g.n) run_forward<Body, C, Shared, 2>(g, r, x, out, stream);
        else if constexpr (C==64 && Shared)
            dense_forward::body<<<2*g.n,128,0,stream>>>(g,r,x,out);
        else run_forward<Body, C, Shared>(g, r, x, out, stream);
    } else if (kind == Start) {
        backward<Start, C, Shared, true><<<g.n, C, 0, stream>>>(g, r, x, dy, out);
    } else if (kind == End) {
        backward<End, C, Shared, false><<<g.n, C, 0, stream>>>(g, r, x, dy, out);
    } else if (C == 64 && g.e >= 16*g.n) {
        const size_t bytes = sizeof(float)*size_t(g.n)*C;
        if (cudaMemsetAsync(out.s, 0, bytes, stream) != cudaSuccess ||
            cudaMemsetAsync(out.v, 0, 3*bytes, stream) != cudaSuccess ||
            cudaMemsetAsync(out.t, 0, 9*bytes, stream) != cudaSuccess)
            throw std::runtime_error("Cannot initialize CUDA message gradients");
        backward<Body, C, Shared, true><<<g.n, C, 0, stream>>>(g, r, x, dy, out);
    } else {
        backward<Body, C, Shared, false><<<g.n, C, 0, stream>>>(g, r, x, dy, out);
    }
}

void run(const Geometry& g, const Radial& r, int kind, const float* const* x,
         const float* const* dy, float* const* out, cudaStream_t stream, bool reverse) {
    if (kind < Start || kind > End || g.n < 1 || g.e < 0 ||
        g.c < 16 || g.c > 128 || (g.c & (g.c-1)) || g.n > (2147483647-127)/(2*g.c))
        throw std::invalid_argument("Invalid CUDA message kind, shape or channel count");
    if (!r.table || r.origin < 1 || r.scale < 0 || (!r.scale && r.origin!=g.e) ||
        r.power < 0 || r.power > 16 ||
        !(0.f <= r.start && r.start < r.cutoff && double(r.scale)*r.cutoff <= r.origin))
        throw std::invalid_argument("Invalid CUDA message radial table");
    const Input features{x[0], x[1], x[2]};
    const Input grads = reverse ? Input{dy[0], dy[1], dy[2]} : Input{};
    const Output result = reverse && kind == Start ? Output{} : Output{out[0], out[1], out[2]};
    switch (g.c) {
        case 16: dispatch<16>(g,r,kind,features,grads,result,stream,reverse); break;
        case 32:
            if(g.points) dispatch<32,true>(g,r,kind,features,grads,result,stream,reverse);
            else dispatch<32>(g,r,kind,features,grads,result,stream,reverse);
            break;
        case 64:
            if (g.points) dispatch<64,true>(g,r,kind,features,grads,result,stream,reverse);
            else dispatch<64>(g,r,kind,features,grads,result,stream,reverse);
            break;
        case 128: dispatch<128>(g,r,kind,features,grads,result,stream,reverse); break;
    }
}
} // namespace

void message_forward(const Geometry& g, const Radial& r, int kind,
                     const float* const* x, float* const* y, cudaStream_t stream) {
    run(g, r, kind, x, nullptr, y, stream, false);
}

void message_backward(const Geometry& g, const Radial& r, int kind,
                      const float* const* x, const float* const* dy, float* const* dx,
                      cudaStream_t stream) {
    run(g, r, kind, x, dy, dx, stream, true);
}

void body_tile(const Geometry& g,const Radial& r,int first,int count,
               const float* const* x,float* const* y,cudaStream_t stream) {
    if (!g.points || (g.c!=64 && g.c!=32) || first<0 || count<=0 || first>g.n-count ||
        !r.table || r.origin<1 || r.scale<=0 || r.power<0 || r.power>16 ||
        !(0.f<=r.start && r.start<r.cutoff && double(r.scale)*r.cutoff<=r.origin))
        throw std::invalid_argument("Invalid body tile geometry");
    Geometry rows=g;
    rows.ip+=first;
    // Leave rows.n unchanged. It bounds global source indices. Both kernels
    // map exactly the count selected centers, without excess center lanes.
    const Input input{x[0],x[1],x[2]};
    const Output out{y[0],y[1],y[2]};
    if (g.c==32)
        forward<Body,32,true,1><<<count,32,0,stream>>>(rows,r,input,out);
    else if (g.e<16*g.n)
        forward<Body,64,true,2><<<count,128,0,stream>>>(rows,r,input,out);
    else
        dense_forward::body<<<2*count,128,0,stream>>>(rows,r,input,out);
}

#include "grouped_forward.cuh"
#include "body32_forward.cuh"
#include "body32_backward.cuh"

void end_pull32(const Geometry& g,const Radial& r,const Layer& l,const float* const* x,
                const float* grad,float* const* y,cudaStream_t stream) {
    using namespace endpoints32;
    const Input w{l.channel[0].forward.w,l.channel[1].forward.w,l.channel[2].forward.w};
    rows<true,true,true><<<(g.n-1)/Warps+1,C*Warps,0,stream>>>(
        g,r,{x[0],x[1],x[2]},{grad,nullptr,nullptr},{y[0],y[1],y[2]},w);
}
