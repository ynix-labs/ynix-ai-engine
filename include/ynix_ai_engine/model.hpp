#pragma once

#include "ynix_ai_engine/gguf.hpp"

#include <cstddef>
#include <filesystem>
#include <span>

namespace ynix_ai_engine {

struct TensorTypeLayout { std::uint32_t block_elements; std::uint32_t block_bytes; };
TensorTypeLayout tensor_type_layout(std::uint32_t type);
std::uint64_t tensor_byte_size(const TensorInfo& tensor);

// Maps the GGUF file into virtual address space; Windows pages tensor data on demand.
class MappedGguf {
public:
    explicit MappedGguf(const std::filesystem::path& path);
    ~MappedGguf();
    MappedGguf(const MappedGguf&) = delete;
    MappedGguf& operator=(const MappedGguf&) = delete;
    const GgufInfo& info() const noexcept { return info_; }
    std::span<const std::byte> tensor_data(const TensorInfo& tensor) const;
    void validate_tensor_ranges() const;
private:
    GgufInfo info_;
    void* file_handle_{};
    void* mapping_handle_{};
    const std::byte* mapped_data_{};
};

} // namespace ynix_ai_engine
