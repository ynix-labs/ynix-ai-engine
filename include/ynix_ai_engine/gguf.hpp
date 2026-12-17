#pragma once

#include <cstdint>
#include <filesystem>
#include <istream>
#include <string>
#include <variant>
#include <vector>

namespace ynix_ai_engine {

using MetadataValue = std::variant<std::uint64_t, std::int64_t, double, bool, std::string,
                                   std::vector<std::uint64_t>, std::vector<std::int64_t>, std::vector<double>,
                                   std::vector<std::string>>;

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t type{};
    std::uint64_t relative_data_offset{};
};

struct GgufInfo {
    std::uint32_t version{};
    std::uint64_t file_size{};
    std::uint64_t data_offset{};
    std::vector<std::pair<std::string, MetadataValue>> metadata;
    std::vector<TensorInfo> tensors;

    const MetadataValue* find_metadata(const std::string& key) const;
};

GgufInfo read_gguf(const std::filesystem::path& path);
std::string metadata_to_string(const MetadataValue& value);
std::string tensor_type_name(std::uint32_t type);

} // namespace ynix_ai_engine
