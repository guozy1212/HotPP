#include "packed_linear.cuh"

#include <cuda_fp16.h>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace {

// Each warp owns 16 rows. The four lanes of a group hold
// two rows of the A fragment and a pair of adjacent output channels.
__device__ __forceinline__ void mma(float4& d, uint4 a, uint2 b) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
#else
    // Only the opt-in compensated kernel needs SM80 or later.
    asm volatile("trap;");
#endif
}

__device__ __forceinline__ unsigned bits(__half2 h) {
    const __half2_raw raw = h;
    return unsigned(raw.x) | (unsigned(raw.y) << 16);
}

__device__ __forceinline__ void split(float2 x, float scale, unsigned& hi, unsigned& lo) {
    x.x *= scale;
    x.y *= scale;
    __half2 top = __float22half2_rn(x);
    float2 restored = __half22float2(top);
    hi = bits(top);
    lo = bits(__floats2half2_rn((x.x-restored.x)*1024.f, (x.y-restored.y)*1024.f));
}

__device__ __forceinline__ uint2 b_fragment(const void* w, size_t offset) {
    // B is column major from the MMA instruction's point of view.
    const unsigned* p = static_cast<const unsigned*>(w) + offset/2;
    return make_uint2(p[0], p[4]);
}

// Interleave half pairs for one coalesced uint4 load per MMA weight
// fragment. The two FP16 source arrays are ordinary row-major [N,K].
// Destination half layout: [K/16, N, 4, high/low, two 8-wide groups, 2].
__global__ void interleave(const unsigned* hi, const unsigned* lo,
                           int k, int n, uint4* out, int count) {
    const int t=blockIdx.x*blockDim.x+threadIdx.x;
    if (t>=count) return;
    const int row=(t/4)%n, strip=(t/4)/n;
    const int src=row*(k/2)+strip*8+t%4;
    out[t]=make_uint4(hi[src],hi[src+4],lo[src],lo[src+4]);
}

// Weight rows are pre-split in each orientation. The same kernel implements
// y = x W^T + b and the input VJP with a separately packed transpose.
template<int Tiles, bool Packed=false>
__global__ void compensated(Linear l, int m, const float* x, float* y, bool add,
                            const uint4* packed) {
    const int lane = threadIdx.x;
    const int group = lane / 4, pair = 2 * (lane % 4);
    const int first = 16 * (blockIdx.x * blockDim.y + threadIdx.y);
    if (first >= m) return;  // uniform for the entire warp
    const int row = first + group;
    const int col = blockIdx.y * (Tiles*8);
    float4 acc[Tiles] = {};

    for (int k = 0; k < l.k; k += 32) {
        uint4 ah[2], al[2];
        float inverse[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = row + 8*r;
            float2 v[4];
            unsigned peak = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                // Suppress out-of-bounds reads in the last warp. The stores
                // below remain masked, so clamping does not create extra rows.
                const size_t pos = size_t(min(i,m-1))*l.k + k + pair + j*8;
                v[j] = *reinterpret_cast<const float2*>(x + pos);
                peak = max(peak, __float_as_uint(fabsf(v[j].x)));
                peak = max(peak, __float_as_uint(fabsf(v[j].y)));
            }
            peak = max(peak, __shfl_xor_sync(0xffffffff, peak, 1));
            peak = max(peak, __shfl_xor_sync(0xffffffff, peak, 2));
            // Bring each finite, normal row strip to a peak in [1024,2048).
            // Keep both the scale and its reciprocal representable in FP32.
            const unsigned e = min(253u, 264u - (peak >> 23));
            const float scale = __uint_as_float(e << 23);
            inverse[r] = __uint_as_float((254u-e) << 23);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                if (r == 0) {
                    split(v[2*j], scale, ah[j].x, al[j].x);
                    split(v[2*j+1], scale, ah[j].z, al[j].z);
                } else {
                    split(v[2*j], scale, ah[j].y, al[j].y);
                    split(v[2*j+1], scale, ah[j].w, al[j].w);
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < Tiles; ++j) {
            uint2 h0,h1,d0,d1;
            if constexpr (Packed) {
                const int t = ((k/16)*l.n + col + 8*j)*4 + lane;
                const uint4 a = packed[t], b = packed[t+4*l.n];
                h0=make_uint2(a.x,a.y); d0=make_uint2(a.z,a.w);
                h1=make_uint2(b.x,b.y); d1=make_uint2(b.z,b.w);
            } else {
                const size_t offset = size_t(col + 8*j + group)*l.k + k + pair;
                h0=b_fragment(l.hi,offset); h1=b_fragment(l.hi,offset+16);
                d0=b_fragment(l.lo,offset); d1=b_fragment(l.lo,offset+16);
            }
            float4 p = {};
            // Add the two small cross-products before the leading product.
            // Both residual halves carry a factor of 1024. Omit low*low.
            mma(p, ah[0], d0);
            mma(p, ah[1], d1);
            mma(p, al[0], h0);
            mma(p, al[1], h1);
            p.x *= 1.f/1024; p.y *= 1.f/1024;
            p.z *= 1.f/1024; p.w *= 1.f/1024;
            mma(p, ah[0], h0);
            mma(p, ah[1], h1);
            const float2 inv = *reinterpret_cast<const float2*>(l.inverse + col + 8*j + pair);
            acc[j].x += (p.x * inv.x) * inverse[0];
            acc[j].y += (p.y * inv.y) * inverse[0];
            acc[j].z += (p.z * inv.x) * inverse[1];
            acc[j].w += (p.w * inv.y) * inverse[1];
        }
    }
    #pragma unroll
    for (int j = 0; j < Tiles; ++j) {
        const int c = col + 8*j + pair;
        const float2 bias = l.bias ? *reinterpret_cast<const float2*>(l.bias+c)
                                   : make_float2(0.f, 0.f);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = row + r*8;
            if (i < m) {
                auto dst = reinterpret_cast<float2*>(y + size_t(i)*l.n + c);
                float2 v = r ? make_float2(acc[j].z, acc[j].w) : make_float2(acc[j].x, acc[j].y);
                v.x += bias.x;
                v.y += bias.y;
                if (add) { v.x += dst->x; v.y += dst->y; }
                *dst = v;
            }
        }
    }
}

__global__ void add_bias(float* y, const float* bias, size_t count, int n) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count;
         i += size_t(blockDim.x)*gridDim.x)
        y[i] += bias[i % n];
}

// One thread owns every component of one atom/channel. Recompute the gate
// during the VJP so no auxiliary activation buffer survives a layer.
template <int P, bool Backward>
__global__ void silu(size_t count, int c, const float* x, const float* residual,
                     const float* weight, const float* bias, const float* grad, float* out) {
    const size_t index = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (index >= count) return;
    if (P == 1) {
        const float v = x[index];
        const float s = 1.f / (1.f + expf(-v));
        out[index] = Backward ? grad[index] * (s * (1.f + v*(1.f-s)))
                              : v*s + (residual ? residual[index] : 0.f);
        return;
    }
    const int channel = (c & (c-1)) ? index % c : int(index & (c-1));
    const size_t base = (index-channel)*P + channel;
    float vals[P], grads[P], norm = 0.f, dot = 0.f;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        vals[p] = x[base + p*c];
        norm += vals[p]*vals[p];
        if (Backward) {
            grads[p] = grad[base + p*c];
            dot += grads[p] * vals[p];
        }
    }
    const float w = weight[channel];
    const float gate = 1.f / (1.f + expf(-(w*norm + bias[channel])));
    const float scale = 2.f * w * (dot * gate * (1.f-gate));
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const size_t pos = base + p*c;
        out[pos] = Backward ? gate*grads[p] + scale*vals[p]
                            : gate*vals[p] + (residual ? residual[pos] : 0.f);
    }
}

inline bool aligned(const void* p, unsigned bytes) {
    return (reinterpret_cast<uintptr_t>(p) & (bytes-1)) == 0;
}

inline void check_launch() {
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

}  // namespace

const PackedMatrices::Entry* PackedMatrices::find(const Linear& l) const {
    for (const auto& e : entries)
        if (e.hi==l.hi && e.lo==l.lo && e.k==l.k && e.n==l.n) return &e;
    return nullptr;
}

void PackedMatrices::collect(const Potential& p, bool derivatives) {
    entries.clear();
    bool needs_mma=false;
    auto include=[&](const Linear& l) {
        needs_mma |= l.hi!=nullptr;
        if (l.hi && l.lo && l.inverse && l.k>0 && l.n>0 && !(l.k%64) && !(l.n%64)
            && l.n/32<=65535 && size_t(l.k)*l.n<=INT32_MAX
            && aligned(l.hi,4) && aligned(l.lo,4) && aligned(l.inverse,8)
            && aligned(l.bias,8) && !find(l))
            entries.push_back({l.hi,l.lo,l.k,l.n,nullptr});
    };
    for (int i=0;i<p.count;++i) {
        const auto& layer=p.layers[i];
        for (int q=0;q<(i ? 3 : 1);++q) {
            include(layer.channel[q].forward);
            if (derivatives && i) include(layer.channel[q].reverse);
        }
        for (int q=0;q<(i+1<p.count ? 3 : 1);++q) {
            include(layer.projection[q].forward);
            if (derivatives) include(layer.projection[q].reverse);
        }
    }
    include(p.readout.forward);
    if (derivatives) include(p.readout.reverse);
    if (needs_mma) {
        // All MMA variants in this translation unit share __CUDA_ARCH__.
        // Old PTX JIT-compiled on a newer GPU retains the pre-SM80 trap.
        // Query the virtual target, not the device or binary version.
        cudaFuncAttributes attr{};
        const auto status=cudaFuncGetAttributes(&attr,compensated<4,true>);
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
        if (attr.ptxVersion<80)
            throw std::runtime_error("Compensated HotPP requires a compute_80 or newer "
                                     "CUDA build. Rebuild for the target GPU or disable compensation.");
    }
}

bool PackedMatrices::enqueue(cudaStream_t stream) const {
    for (const auto& e : entries) {
        const int count=e.k*e.n/4;
        interleave<<<(count+255)/256,256,0,stream>>>(
            static_cast<const unsigned*>(e.hi),static_cast<const unsigned*>(e.lo),
            e.k,e.n,e.data,count);
    }
    return !entries.empty();
}

void PackedMatrices::apply(cublasHandle_t handle, cudaStream_t stream, const Linear& l,
                           int m, const float* x, float* y, bool add) const {
    const Entry* e=l.hi ? find(l) : nullptr;
    if (!e || !e->data || m<=0 || !x || !y || !l.inverse || !aligned(l.inverse,8)
        || !aligned(l.bias,8) || !aligned(x,8) || !aligned(y,8)) {
        linear(handle,stream,l,m,x,y,add);
        return;
    }
    const int warps=m<2048 ? 1 : 4;
    const dim3 grid((m-1)/(16*warps)+1,l.n/32);
    compensated<4,true><<<grid,dim3(32,warps),0,stream>>>(l,m,x,y,add,e->data);
    check_launch();
}

void linear(cublasHandle_t handle, cudaStream_t stream, const Linear& l, int m,
            const float* x, float* y, bool add) {
    if (m == 0) return;
    if (m < 0 || l.k <= 0 || l.n <= 0 || !x || !y)
        throw std::runtime_error("Invalid native projection dimensions or buffers");
    if (l.hi && l.lo && l.inverse && l.k % 32 == 0 && l.n % 64 == 0 &&
        l.n/64 <= 65535 && aligned(x,8) && aligned(y,8) && aligned(l.bias,8) &&
        aligned(l.hi,4) && aligned(l.lo,4) && aligned(l.inverse,8)) {
        if (m < 8192) {
            const dim3 grid((m-1)/16+1, l.n/16);
            compensated<2><<<grid, dim3(32,1), 0, stream>>>(l, m, x, y, add, nullptr);
        } else {
            const dim3 grid((m-1)/64+1, l.n/64);
            compensated<8><<<grid, dim3(32,4), 0, stream>>>(l, m, x, y, add, nullptr);
        }
        check_launch();
        return;
    }
    if (!l.w || !handle) throw std::runtime_error("Missing FP32 weight or cuBLAS handle");
    // Row-major x @ w.T is column-major w.T @ x with the operands reversed.
    const float alpha = 1.f, beta = add ? 1.f : 0.f;
    const auto status = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N, l.n, m, l.k, &alpha,
        l.w, CUDA_R_32F, l.k, x, CUDA_R_32F, l.k, &beta, y, CUDA_R_32F, l.n,
        CUBLAS_COMPUTE_32F_PEDANTIC, CUBLAS_GEMM_DEFAULT);
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("Native cuBLAS projection failed");
    if (l.bias) {
        const size_t count = size_t(m)*l.n;
        const size_t blocks = (count+255)/256;
        add_bias<<<blocks < 65535 ? blocks : 65535, 256, 0, stream>>>(y, l.bias, count, l.n);
        check_launch();
    }
}

void activate(cudaStream_t stream, int n, int c, int parts, const float* x,
              const float* residual, const float* weight, const float* bias,
              const float* grad, float* out) {
    if (n == 0) return;
    const size_t count = size_t(n)*c;
    if (n < 0 || c <= 0 || count > size_t(0x7fffffff)*256 || !x || !out ||
        (parts != 1 && (!weight || !bias)))
        throw std::runtime_error("Invalid native activation dimensions or buffers");
    const int blocks = (count+255)/256;
    auto run = [&](auto rank) {
        constexpr int p = decltype(rank)::value;
        if (grad)
            silu<p,true><<<blocks,256,0,stream>>>(count,c,x,nullptr,weight,bias,grad,out);
        else
            silu<p,false><<<blocks,256,0,stream>>>(count,c,x,residual,weight,bias,nullptr,out);
    };
    switch (parts) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 9: run(std::integral_constant<int, 9>{}); break;
        default: throw std::runtime_error("TensorSilu expects 1, 3 or 9 components");
    }
    check_launch();
}
