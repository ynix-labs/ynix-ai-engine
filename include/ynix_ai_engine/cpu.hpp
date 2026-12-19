#pragma once

#include "ynix_ai_engine/gguf.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace ynix_ai_engine {

std::size_t cpu_worker_count();

// Matrix-vector multiply for quantized GGUF tensors with dimensions [K, M].
// Supports Q4_K and Q6_K and decodes one 256-weight block at a time.
std::vector<float> cpu_matvec(const TensorInfo& tensor,
                              std::span<const std::byte> weights,
                              std::span<const float> input);

struct CpuMatVecRequest {
    const TensorInfo* tensor{};
    std::span<const std::byte> weights;
};

// Executes independent projections sharing the same activation in one CPU work pass.
std::vector<std::vector<float>> cpu_matvec_batch(std::span<const CpuMatVecRequest> requests,
                                                 std::span<const float> input);

std::vector<float> cpu_embedding(const TensorInfo& tensor,
                                 std::span<const std::byte> weights,
                                 std::uint32_t token_id);

std::vector<float> cpu_load_vector(const TensorInfo& tensor,
                                   std::span<const std::byte> values);

} // namespace ynix_ai_engine
