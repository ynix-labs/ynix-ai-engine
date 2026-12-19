#define NOMINMAX
#include "ynix_ai_engine/model.hpp"

#include <limits>
#include <stdexcept>
#include <windows.h>

namespace ynix_ai_engine {
namespace {
[[noreturn]] void throw_windows_error(const char* action) {
    throw std::runtime_error(std::string(action) + " (Windows error " + std::to_string(GetLastError()) + ")");
}

std::uint64_t tensor_elements(const TensorInfo& tensor) {
    std::uint64_t count = 1;
    for (const auto dimension : tensor.dimensions) {
        if (dimension != 0 && count > std::numeric_limits<std::uint64_t>::max() / dimension)
            throw std::runtime_error("dimensoes de tensor excedem limite: " + tensor.name);
        count *= dimension;
    }
    return count;
}
} // namespace

TensorTypeLayout tensor_type_layout(std::uint32_t type) {
    switch (type) {
    case 0: return {1, 4}; case 1: return {1, 2}; case 2: return {32, 18};
    case 3: return {32, 20}; case 6: return {32, 22}; case 7: return {32, 24};
    case 8: return {32, 34}; case 9: return {32, 40}; case 10: return {256, 84};
    case 11: return {256, 110}; case 12: return {256, 144}; case 13: return {256, 176};
    case 14: return {256, 210}; case 15: return {256, 292}; case 16: return {256, 66};
    case 17: return {256, 74}; case 18: return {256, 98}; case 19: return {256, 50};
    case 20: return {32, 18}; case 21: return {256, 110}; case 22: return {256, 82};
    case 23: return {256, 136}; case 24: return {1, 1}; case 25: return {1, 2};
    case 26: return {1, 4}; case 27: return {1, 8}; case 28: return {1, 8};
    case 29: return {256, 56}; case 30: return {1, 2}; case 34: return {256, 54};
    case 35: return {256, 66};
    default: throw std::runtime_error("tipo de tensor ainda sem layout implementado: " + tensor_type_name(type));
    }
}

std::uint64_t tensor_byte_size(const TensorInfo& tensor) {
    const auto layout = tensor_type_layout(tensor.type);
    const auto elements = tensor_elements(tensor);
    if (elements % layout.block_elements != 0)
        throw std::runtime_error("dimensoes nao alinham com bloco de quantizacao: " + tensor.name);
    const auto blocks = elements / layout.block_elements;
    if (blocks > std::numeric_limits<std::uint64_t>::max() / layout.block_bytes)
        throw std::runtime_error("tamanho de tensor excede limite: " + tensor.name);
    return blocks * layout.block_bytes;
}

MappedGguf::MappedGguf(const std::filesystem::path& path) : info_(read_gguf(path)) {
    const auto file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw_windows_error("nao foi possivel abrir o modelo mapeado");
    file_handle_ = file;
    const auto mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        const auto error = GetLastError(); CloseHandle(file); file_handle_ = nullptr; SetLastError(error);
        throw_windows_error("nao foi possivel criar mapeamento do modelo");
    }
    mapping_handle_ = mapping;
    const auto view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        const auto error = GetLastError(); CloseHandle(mapping); CloseHandle(file);
        mapping_handle_ = nullptr; file_handle_ = nullptr; SetLastError(error);
        throw_windows_error("nao foi possivel mapear modelo na memoria virtual");
    }
    mapped_data_ = static_cast<const std::byte*>(view);
    try {
        validate_tensor_ranges();
    } catch (...) {
        UnmapViewOfFile(mapped_data_);
        mapped_data_ = nullptr;
        CloseHandle(static_cast<HANDLE>(mapping_handle_));
        mapping_handle_ = nullptr;
        CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
        throw;
    }
}

MappedGguf::~MappedGguf() {
    if (mapped_data_) UnmapViewOfFile(mapped_data_);
    if (mapping_handle_) CloseHandle(static_cast<HANDLE>(mapping_handle_));
    if (file_handle_) CloseHandle(static_cast<HANDLE>(file_handle_));
}

std::span<const std::byte> MappedGguf::tensor_data(const TensorInfo& tensor) const {
    const auto bytes = tensor_byte_size(tensor);
    if (info_.data_offset > info_.file_size ||
        tensor.relative_data_offset > info_.file_size - info_.data_offset)
        throw std::runtime_error("tensor aponta para fora do arquivo GGUF: " + tensor.name);
    const auto absolute_offset = info_.data_offset + tensor.relative_data_offset;
    if (bytes > info_.file_size - absolute_offset || bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("tensor aponta para fora do arquivo GGUF: " + tensor.name);
    return {mapped_data_ + absolute_offset, static_cast<std::size_t>(bytes)};
}

void MappedGguf::validate_tensor_ranges() const {
    for (const auto& tensor : info_.tensors) (void)tensor_data(tensor);
}

} // namespace ynix_ai_engine
