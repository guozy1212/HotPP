// Standalone GPU consumer for test_native_archive.py. Only frame inputs arrive
// on stdin. The FP64 reference stays in the test process.
#include "offline.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    std::vector<T> host;
    T* device = nullptr;

    explicit Buffer(int n) : host(n) { check(cudaMalloc(&device, n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(device); }

    void read(int n, T pad = T{}) {
        require(n >= 0 && n <= int(host.size()), "Invalid array length");
        for (int i = 0; i < n; ++i)
            require(bool(std::cin >> host[i]) && std::isfinite(double(host[i])), "Bad frame value");
        std::fill(host.begin() + n, host.end(), pad);
        check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void write() {
        check(cudaMemcpy(host.data(), device, host.size() * sizeof(T), cudaMemcpyDeviceToHost));
        for (T value : host) {
            require(std::isfinite(value), "Nonfinite prediction");
            std::cout << value << ' ';
        }
    }
};
}  // namespace

int main(int argc, char** argv) try {
    const bool wide=argc==4 && std::string(argv[3])=="double";
    require((argc == 3 || wide) && std::string(argv[2]).size() == 64,
            "Usage: native_archive_runner model.hotpp trusted_sha256 [double] < frames");
    int n, capacity, frames;
    require(bool(std::cin >> n >> capacity >> frames) && n > 0 && n <= 1024 &&
            capacity > 0 && capacity <= 65536 && frames > 0 && frames <= 100,
            "Invalid test fixture dimensions");
    Buffer<int64_t> z(n), src(capacity), dst(capacity);
    Buffer<float> pos(3*n), offsets(3*capacity), scaling(9), volume(1);
    Buffer<double> pos64(3*n), offsets64(3*capacity);
    Buffer<double> energy(1);
    Buffer<float> forces(3*n), virial(9), stress(9);
    Frame frame{z.device, src.device, dst.device, pos.device, offsets.device, scaling.device,
                volume.device, energy.device, forces.device, virial.device, stress.device};
    std::vector<int> elements;
    // Drop the model here to exercise the plan's ownership of device weights.
    auto plan = [&] {
        hotpp::offline::Model model(argv[1], argv[2]);
        elements = model.info().atomic_numbers;
        if (wide) {
            frame.positions = frame.offsets = nullptr;
            return model.prepare(frame, n, capacity, nullptr, Geometry64{pos64.device, offsets64.device});
        }
        return model.prepare(frame, n, capacity, nullptr);
    }();
    require(plan.executable() && plan.bytes() > 0, "Missing native plan");
    std::cout << std::setprecision(17);
    for (int step = 0; step < frames; ++step) {
        int edges;
        require(bool(std::cin >> edges) && edges >= 0 && edges <= capacity, "Bad edge count");
        volume.read(1);
        require(volume.host[0] > 0, "Invalid volume");
        z.read(n);
        for (auto number : z.host)
            require(std::binary_search(elements.begin(), elements.end(), number), "Unknown species");
        if (wide) pos64.read(3*n);
        else pos.read(3*n);
        src.read(edges, INT64_MIN);
        dst.read(edges);
        for (int j = 0; j < edges; ++j)
            require(src.host[j] >= 0 && src.host[j] < n && dst.host[j] >= 0 && dst.host[j] < n,
                    "Invalid directed edge");
        if (wide) offsets64.read(3*edges);
        else offsets.read(3*edges);
        scaling.read(9);
        plan.replay(nullptr);
        check(cudaStreamSynchronize(nullptr));
        energy.write();
        forces.write();
        virial.write();
        stress.write();
        std::cout << '\n';
    }
    std::cin >> std::ws;
    require(std::cin.eof(), "Unexpected trailing frame data");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
