#pragma once

#include "engine.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

// No libtorch, Python runtime, or checkpoint reader is needed for this API.
// Positions and offsets are in angstrom, energy and virial in eV, forces in
// eV/angstrom, stress in eV/angstrom^3. Species are atomic numbers, not indices
// into the compact species list. The caller owns and updates the device Frame.
namespace hotpp::offline {

struct Info {
    int version = 1;
    int abi = 1;
    int width = 0, depth = 0, packed_pairs = 0;
    bool compensation_requested = false;
    float cutoff = 0, mean = 0, stddev = 0;
    std::vector<int> atomic_numbers;
    std::string sha256;  // Digest of the complete file, as reported by sha256sum
};

// Fully parse on the CPU. Pass an independently trusted lowercase SHA-256
// to verify provenance. Without it the embedded hash checks integrity only.
Info inspect(const std::string& path, const std::string& expected_sha256 = {});

struct ModelState;
struct PlanState;

class Plan {
public:
    void replay(cudaStream_t stream) const;
    std::size_t bytes() const;
    cudaGraphExec_t executable() const;  // Borrowed, valid only while the Plan lives
private:
    friend class Model;
    explicit Plan(std::shared_ptr<PlanState> state);
    std::shared_ptr<PlanState> state_;
};

class Model {
public:
    explicit Model(const std::string& path, const std::string& expected_sha256 = {});
    const Info& info() const;
    const Potential& potential() const;  // Borrowed; pointers refer to the upload device

    // Frame buffers must stay alive and retain their shapes through replay.
    // Use src[e]=INT64_MIN for padding. Supply positive nonzero edge distances
    // and supported atomic numbers, and keep the preparation device current.
    // The returned plan retains all model allocations. Use one plan per stream.
    Plan prepare(const Frame& frame, int atoms, int capacity, cudaStream_t stream) const;
    Plan prepare(const Frame& frame, int atoms, int capacity, cudaStream_t stream,
                 Geometry64 wide) const;
private:
    std::shared_ptr<ModelState> state_;
};

}  // namespace hotpp::offline
