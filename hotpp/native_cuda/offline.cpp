// Standalone CPU validation (Ubuntu, CUDA toolkit, OpenSSL):
// g++ -O2 -std=c++17 -I/usr/local/cuda/include -DHOTPP_OFFLINE_VERIFY_MAIN offline.cpp -lcrypto -o verify
// ./verify model.hotpp [trusted-file-sha256]
// Deployment: compile without HOTPP_OFFLINE_VERIFY_MAIN and link this translation
// unit with engine.cu, linear.cu and messages.cu using nvcc -lcublas -lcrypto.
// On Ubuntu with the runtime-only OpenSSL 3 package use -l:libcrypto.so.3.
#include "offline.h"

#include <cuda_fp16.h>
#if __has_include(<openssl/sha.h>)
#include <openssl/sha.h>
#else
// Public OpenSSL one-shot ABI. The system libcrypto still supplies the hash.
extern "C" unsigned char* SHA256(const unsigned char*, std::size_t, unsigned char*);
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace hotpp::offline {
namespace {

using Byte = unsigned char;
using Floats = std::vector<float>;
constexpr std::size_t max_payload = 256u << 20;
constexpr std::size_t header_size = 24, digest_size = 32;
constexpr char tag[] =
    "MiaoNet/node_j/TensorSilu;Z;angstrom;eV;eV/angstrom;eV/angstrom^3;"
    "norm=folded;fp32;hermite3-inline;optional=fp16x3-v1\n";
constexpr Byte first[] = {0,0,0, 0,1,1, 0,2,2};
constexpr Byte middle[] = {0,0,0, 0,1,1, 0,2,2, 1,0,1, 1,1,0, 1,1,2,
                           1,2,1, 2,0,2, 2,1,1, 2,2,0, 2,2,2};
constexpr Byte last[] = {0,0,0, 1,1,0, 2,2,0};

void require(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::array<Byte, digest_size> digest(const Byte* bytes, std::size_t size) {
    std::array<Byte,digest_size> h;
    require(SHA256(bytes,size,h.data()) != nullptr, "OpenSSL SHA256 failed");
    return h;
}

std::string hex_digest(const Byte* bytes, std::size_t size) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (Byte b : digest(bytes,size)) {
        out += hex[b >> 4];
        out += hex[b & 15];
    }
    return out;
}

// Unsigned little-endian fields are decoded individually. No archive value
// is used as a pointer, byte offset, or native object representation.
struct Reader {
    const Byte* cur;
    std::size_t left;

    const Byte* take(std::size_t n) {
        require(n <= left, "Truncated native archive");
        const auto* data = cur;
        cur += n;
        left -= n;
        return data;
    }
    void expect(const void* bytes, std::size_t n) {
        require(std::memcmp(take(n),bytes,n)==0, "Unknown native archive layout");
    }
    uint32_t u32() {
        const auto* p = take(4);
        return uint32_t(p[0]) | (uint32_t(p[1])<<8) | (uint32_t(p[2])<<16) | (uint32_t(p[3])<<24);
    }
    int bounded(int lo, int hi) {
        uint32_t v = u32();
        require(v >= uint32_t(lo) && v <= uint32_t(hi), "Invalid archive count or flags");
        return int(v);
    }
    float scalar() {
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        uint32_t word = u32();
        require((word & 0x7f800000u) != 0x7f800000u, "Nonfinite native parameter");
        float v;
        std::memcpy(&v,&word,sizeof(v));
        return v;
    }
    Floats floats(std::size_t n) {
        require(n <= left/4, "Truncated native tensor");
        Floats data(n);
        for (auto& v : data) v = scalar();
        return data;
    }
};

struct Pack {
    std::vector<__half> high, low;
    Floats inverse;
};

Pack split_weights(const Floats& matrix, int n, int k) {
    Pack p;
    p.high.resize(matrix.size());
    p.low.resize(matrix.size());
    p.inverse.resize(n);
    for (int i=0; i<n; ++i) {
        float peak = 0.f;
        for (int j=0; j<k; ++j) {
            float a = std::abs(matrix[i*k+j]);
            require(a==0.f || (a>=0x1p-64f && a<=0x1p64f), "Unsafe compensated weight magnitude");
            peak = std::max(peak,a);
        }
        int exponent = 0;
        std::frexp(peak,&exponent);
        int shift = std::clamp(11-exponent,-126,126);
        p.inverse[i] = std::ldexp(1.f,-shift);
        for (int j=0; j<k; ++j) {
            int a = i*k+j;
            float x = std::ldexp(matrix[a],shift);
            p.high[a] = __float2half_rn(x);
            float h = __half2float(p.high[a]);
            p.low[a] = __float2half_rn((x-h)*1024.f);
            float restored = (h + __half2float(p.low[a])/1024.f)*p.inverse[i];
            require(std::abs(restored-matrix[a]) <= 2.e-6f*std::abs(matrix[a]),
                    "Compensated weight failed reconstruction");
        }
    }
    return p;
}

struct Matrix {
    int k=0, n=0;
    Floats w, wt, bias;
    Pack forward, reverse;
};

Matrix matrix(Reader& r, int k, int n, int& packed, bool allow) {
    require(r.u32()==unsigned(k) && r.u32()==unsigned(n), "Projection shape mismatch");
    int flags = r.bounded(0,3);
    Matrix m;
    m.k = k;
    m.n = n;
    // k,n are derived from the checked architecture, never from a file stride.
    m.w = r.floats(std::size_t(k)*n);
    if (flags & 1) m.bias = r.floats(n);
    m.wt.resize(m.w.size());
    for (int i=0; i<n; ++i)
        for (int j=0; j<k; ++j) m.wt[j*n+i] = m.w[i*k+j];
    if (flags & 2) {
        require(allow && k>=64 && k<=256 && k%64==0 && n>=64 && n<=128,
                "Unsupported compensated projection");
        m.forward = split_weights(m.w,n,k);
        m.reverse = split_weights(m.wt,k,n);
        ++packed;
    }
    return m;
}

struct Block {
    int origin, scale, power;
    float cutoff, start;
    Floats table;
    Matrix channel[3], projection[3];
    Floats gate_w[3], gate_b[3];
};

struct Decoded {
    Info info;
    float bias;
    Floats embedding, ground, output;
    std::vector<Block> layers;
    Matrix readout;
};

Decoded decode(const std::string& path, const std::string& expected) {
    std::ifstream file(path,std::ios::binary | std::ios::ate);
    require(bool(file),"Cannot open native archive");
    std::streamoff len = file.tellg();
    require(len >= std::streamoff(header_size+digest_size) &&
            len <= std::streamoff(header_size+max_payload+digest_size), "Invalid archive size");
    std::vector<Byte> bytes(static_cast<std::size_t>(len));
    file.seekg(0);
    file.read(reinterpret_cast<char*>(bytes.data()),len);
    require(bool(file) && file.peek()==std::ifstream::traits_type::eof(), "Archive read failed");
    std::size_t body = bytes.size()-digest_size;
    const auto hash = digest(bytes.data(),body);
    require(std::equal(hash.begin(),hash.end(),bytes.data()+body), "Archive SHA-256 mismatch");
    Decoded m;
    Info& info = m.info;
    info.sha256 = hex_digest(bytes.data(),bytes.size());
    require(expected.empty() || expected==info.sha256, "Trusted SHA-256 mismatch");
    Reader r{bytes.data(),body};
    r.expect("HOTPPN1",8);
    require(r.u32()==1 && r.u32()==1, "Unsupported archive version or engine ABI");
    const uint64_t low = r.u32(), high = r.u32();
    require((low | (high<<32)) == r.left, "Bad archive payload length");
    r.expect(tag,sizeof(tag)-1);
    int c = info.width = r.bounded(16,128);
    require(c==16 || c==32 || c==64 || c==128, "Unsupported channel count");
    int depth = info.depth = r.bounded(2,64);
    int nz = r.bounded(1,119), active = r.bounded(1,nz);
    info.compensation_requested = bool(r.bounded(0,1));
    info.packed_pairs = r.bounded(0,6*depth);
    info.mean = r.scalar();
    info.stddev = r.scalar();
    m.bias = r.scalar();
    info.cutoff = r.scalar();
    require(info.stddev>=0.f && info.cutoff>0.f, "Bad normalization or cutoff");
    m.embedding.assign(nz*c,std::numeric_limits<float>::quiet_NaN());
    m.ground.assign(nz,0.f);
    int previous = -1;
    for (int i=0; i<active; ++i) {
        int z = r.bounded(previous+1,nz-1);
        previous = z;
        info.atomic_numbers.push_back(z);
        m.ground[z] = r.scalar();
        for (int j=0; j<c; ++j) m.embedding[z*c+j] = r.scalar();
    }
    require(previous==nz-1, "Invalid sparse embedding extent");
    int packed = 0;
    float max_cutoff = 0.f;
    m.layers.resize(depth);
    for (int i=0; i<depth; ++i) {
        auto& b = m.layers[i];
        int kind = !i ? 0 : (i+1==depth ? 2 : 1);
        int count = kind==1 ? 11 : 3;
        require(r.u32()==unsigned(kind) && r.u32()==unsigned(count), "Invalid coupling count");
        r.expect(!kind ? first : (kind==1 ? middle : last),3*count);
        b.origin = r.bounded(1,4'000'000/(3*c));
        b.scale = r.bounded(128,2048);
        b.power = r.bounded(0,16);
        b.cutoff = r.scalar();
        b.start = r.scalar();
        require(!(b.scale & (b.scale-1)) && b.start>=0.f && b.start<b.cutoff &&
                (!b.power || b.start==0.f) && std::ceil(double(b.cutoff)*b.scale)==b.origin,
                "Invalid radial metadata");
        max_cutoff = std::max(max_cutoff,b.cutoff);
        b.table = r.floats(std::size_t(b.origin+1)*12*c);
        for (int q=0; q<(kind ? 3 : 1); ++q)
            b.channel[q] = matrix(r,c,c,packed,info.compensation_requested);
        for (int q=0; q<(kind==2 ? 1 : 3); ++q) {
            int paths = !kind ? 1 : (q ? 4 : 3);
            b.projection[q] = matrix(r,paths*c,c,packed,info.compensation_requested);
            if (q) {
                b.gate_w[q] = r.floats(c);
                b.gate_b[q] = r.floats(c);
            }
        }
    }
    require(max_cutoff==info.cutoff && packed==info.packed_pairs, "Inconsistent model metadata");
    m.readout = matrix(r,c,c,packed,false);
    m.output = r.floats(c);
    require(!r.left,"Unexpected trailing model data");
    return m;
}

}  // namespace

Info inspect(const std::string& path, const std::string& expected) {
    return decode(path,expected).info;
}

#ifndef HOTPP_OFFLINE_VERIFY_MAIN
namespace {
void cuda_check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void current_device(int expected) {
    int actual;
    cuda_check(cudaGetDevice(&actual));
    require(actual==expected,"Native model belongs to a different CUDA device");
}

struct CleanupDevice {
    int restore = -1;
    explicit CleanupDevice(int owner) {
        int current;
        if (owner>=0 && cudaGetDevice(&current)==cudaSuccess && owner!=current &&
            cudaSetDevice(owner)==cudaSuccess) restore=current;
    }
    ~CleanupDevice() { if (restore>=0) cudaSetDevice(restore); }
};
}  // namespace

struct ModelState {
    int device = -1;
    Info info;
    std::vector<void*> allocations;
    Potential p{};
    std::vector<Layer> layers;

    ~ModelState() {
        CleanupDevice guard(device);
        for (void* ptr : allocations) if (ptr) cudaFree(ptr);
    }
    template<class T> const T* upload(const std::vector<T>& data) {
        if (data.empty()) return nullptr;
        require(data.size()<=max_payload/sizeof(T),"Device allocation size overflow");
        std::size_t size = data.size()*sizeof(T);
        allocations.push_back(nullptr);
        void*& ptr = allocations.back();
        cuda_check(cudaMalloc(&ptr,size));
        cuda_check(cudaMemcpy(ptr,data.data(),size,cudaMemcpyHostToDevice));
        return static_cast<const T*>(ptr);
    }
    Pair bind(const Matrix& m) {
        auto& f=m.forward;
        auto& r=m.reverse;
        return {{m.k,m.n,upload(m.w),upload(m.bias),upload(f.high),upload(f.low),upload(f.inverse)},
                {m.n,m.k,upload(m.wt),nullptr,upload(r.high),upload(r.low),upload(r.inverse)}};
    }
    void install(const Decoded& m) {
        info = m.info;
        require(hotpp_abi_version()==info.abi,"Incompatible native library");
        cuda_check(cudaGetDevice(&device));
        if (info.packed_pairs) {
            int sm;
            cuda_check(cudaDeviceGetAttribute(&sm,cudaDevAttrComputeCapabilityMajor,device));
            require(sm>=8, "Compensated native archive requires SM80 or newer");
        }
        layers.resize(info.depth);
        for (int i=0; i<info.depth; ++i) {
            const auto& src = m.layers[i];
            auto& dst = layers[i];
            dst.radial = {upload(src.table),src.origin,src.scale,src.power,src.cutoff,src.start};
            for (int q=0;q<3;++q) {
                dst.channel[q] = bind(src.channel[q]);
                dst.projection[q] = bind(src.projection[q]);
                dst.gate_weight[q] = upload(src.gate_w[q]);
                dst.gate_bias[q] = upload(src.gate_b[q]);
            }
        }
        p = {info.width, info.depth, int(m.ground.size()), info.mean, info.stddev,
             upload(m.embedding), upload(m.ground), layers.data(), bind(m.readout),
             upload(m.output), m.bias};
    }
};

struct PlanState {
    std::shared_ptr<ModelState> model;
    void* graph = nullptr;
    std::size_t bytes = 0;
    cudaStream_t stream = nullptr;
    ~PlanState() {
        if (graph) {
            CleanupDevice guard(model->device);
            hotpp_destroy(graph);
        }
    }
};

Model::Model(const std::string& path, const std::string& expected)
    : state_(std::make_shared<ModelState>()) {
    state_->install(decode(path,expected));
}

const Info& Model::info() const { return state_->info; }
const Potential& Model::potential() const { return state_->p; }

Plan Model::prepare(const Frame& f, int n, int capacity, cudaStream_t stream) const {
    return prepare(f,n,capacity,stream,Geometry64{});
}

Plan Model::prepare(const Frame& f, int n, int capacity, cudaStream_t stream,
                    Geometry64 wide) const {
    current_device(state_->device);
    require(n>0 && capacity>0 && capacity<INT32_MAX/3 &&
            std::size_t(n)*info().width*51<INT32_MAX,"Invalid frame dimensions");
    const bool use_double=wide.positions || wide.offsets;
    require(f.species && f.src && f.dst &&
            (use_double ? (wide.positions && wide.offsets) : (f.positions && f.offsets)) &&
            (f.energy || f.forces || f.virial || f.stress) &&
            (!(f.virial || f.stress) || f.scaling) && (!f.stress || f.volume),
            "Incomplete native device frame");
    auto plan = std::make_shared<PlanState>();
    plan->model = state_;
    plan->stream = stream;
    const auto prepare_plan=info().compensation_requested && (info().width==32 || info().width==64) ?
        hotpp_prepare_sized_tc : hotpp_prepare_sized;
    const char* error=prepare_plan(&state_->p,&f,n,capacity,stream,&plan->graph,&plan->bytes,
                                   wide,0,nullptr,0,nullptr,nullptr);
    if (error) throw std::runtime_error(error);
    return Plan(std::move(plan));
}

Plan::Plan(std::shared_ptr<PlanState> state) : state_(std::move(state)) {}
std::size_t Plan::bytes() const { return state_->bytes; }
cudaGraphExec_t Plan::executable() const { return hotpp_executable(state_->graph); }
void Plan::replay(cudaStream_t stream) const {
    current_device(state_->model->device);
    require(stream==state_->stream,"Replay the native plan on its preparation stream");
    if (auto error=hotpp_replay(state_->graph,stream)) throw std::runtime_error(error);
}
#endif

}  // namespace hotpp::offline

#ifdef HOTPP_OFFLINE_VERIFY_MAIN
int main(int argc,char** argv) {
    if (argc<2 || argc>3) {
        std::cerr << "Usage: verify file [sha256]\n";
        return 2;
    }
    try {
        auto m=hotpp::offline::inspect(argv[1],argc==3 ? argv[2] : "");
        std::cout << m.sha256 << " width=" << m.width << " layers=" << m.depth
                  << " cutoff_A=" << m.cutoff << " packed_pairs=" << m.packed_pairs << " Z=";
        for (int z : m.atomic_numbers) std::cout << z << ' ';
        std::cout << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
#endif
