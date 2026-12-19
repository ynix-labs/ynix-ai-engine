#pragma once

#include "ynix_ai_engine/gguf.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ynix_ai_engine {

struct VulkanMatVecRequest {
    const TensorInfo* tensor{};
    std::span<const std::byte> weights;
};

class VulkanBackend {
public:
    // A zero budget selects 75% of currently available device-local budget for cached weights.
    explicit VulkanBackend(std::size_t weight_cache_budget_bytes = 0);
    ~VulkanBackend();
    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    const std::string& device_name() const noexcept;
    std::size_t device_local_memory_bytes() const noexcept;
    std::size_t device_local_memory_budget_bytes() const noexcept;
    std::size_t device_local_memory_usage_bytes() const noexcept;
    std::size_t available_device_local_memory_bytes() const noexcept;
    bool memory_budget_extension_supported() const noexcept;
    std::size_t weight_cache_budget_bytes() const noexcept;
    std::size_t cached_weight_bytes() const noexcept;
    std::size_t peak_device_local_allocation_bytes() const noexcept;

    // Returns no value for unsupported tensor types or an allocation failure;
    // callers can then use the CPU implementation.
    std::optional<std::vector<float>> try_matvec(const TensorInfo& tensor,
                                                 std::span<const std::byte> weights,
                                                 std::span<const float> input);
    // Executes up to three independent projections sharing the same input
    // vector in one Vulkan queue submission.
    std::optional<std::vector<std::vector<float>>> try_matvec_batch(
        std::span<const VulkanMatVecRequest> requests,
        std::span<const float> input);

    // Runs gate/up GEMVs, SwiGLU activation, and the down GEMV in one queue submission.
    std::optional<std::vector<float>> try_swiglu_down(
        const TensorInfo& gate, std::span<const std::byte> gate_weights,
        const TensorInfo& up, std::span<const std::byte> up_weights,
        const TensorInfo& down, std::span<const std::byte> down_weights,
        std::span<const float> input);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ynix_ai_engine
