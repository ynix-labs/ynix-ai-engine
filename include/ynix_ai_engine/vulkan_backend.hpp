#pragma once

#include "ynix_ai_engine/gguf.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ynix_ai_engine {

class VulkanBackend {
public:
    VulkanBackend();
    ~VulkanBackend();
    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    const std::string& device_name() const noexcept;
    std::size_t device_local_memory_bytes() const noexcept;

    // Returns no value for unsupported tensor types or an allocation failure;
    // callers can then use the CPU implementation.
    std::optional<std::vector<float>> try_matvec(const TensorInfo& tensor,
                                                 std::span<const std::byte> weights,
                                                 std::span<const float> input);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ynix_ai_engine
