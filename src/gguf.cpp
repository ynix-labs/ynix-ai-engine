#include "ynix_ai_engine/gguf.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <type_traits>

namespace ynix_ai_engine {
namespace {

enum class ValueType : std::uint32_t {
    UInt8 = 0, Int8 = 1, UInt16 = 2, Int16 = 3, UInt32 = 4, Int32 = 5,
    Float32 = 6, Bool = 7, String = 8, Array = 9, UInt64 = 10,
    Int64 = 11, Float64 = 12
};

template<class T> T read_scalar(std::istream& in) {
    T value{};
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!in) throw std::runtime_error("arquivo GGUF truncado durante leitura");
    return value;
}

std::string read_string(std::istream& in) {
    const auto size = read_scalar<std::uint64_t>(in);
    if (size > 16 * 1024 * 1024) throw std::runtime_error("string GGUF excede limite de 16 MiB");
    std::string value(static_cast<std::size_t>(size), '\0');
    in.read(value.data(), static_cast<std::streamsize>(size));
    if (!in) throw std::runtime_error("arquivo GGUF truncado durante leitura de string");
    return value;
}

std::uint64_t type_size(ValueType type) {
    switch (type) {
    case ValueType::UInt8: case ValueType::Int8: case ValueType::Bool: return 1;
    case ValueType::UInt16: case ValueType::Int16: return 2;
    case ValueType::UInt32: case ValueType::Int32: case ValueType::Float32: return 4;
    case ValueType::UInt64: case ValueType::Int64: case ValueType::Float64: return 8;
    default: throw std::runtime_error("tipo de metadado GGUF nao pode ser ignorado como escalar");
    }
}

MetadataValue read_value(std::istream& in, ValueType type) {
    switch (type) {
    case ValueType::UInt8: return static_cast<std::uint64_t>(read_scalar<std::uint8_t>(in));
    case ValueType::Int8: return static_cast<std::int64_t>(read_scalar<std::int8_t>(in));
    case ValueType::UInt16: return static_cast<std::uint64_t>(read_scalar<std::uint16_t>(in));
    case ValueType::Int16: return static_cast<std::int64_t>(read_scalar<std::int16_t>(in));
    case ValueType::UInt32: return static_cast<std::uint64_t>(read_scalar<std::uint32_t>(in));
    case ValueType::Int32: return static_cast<std::int64_t>(read_scalar<std::int32_t>(in));
    case ValueType::UInt64: return read_scalar<std::uint64_t>(in);
    case ValueType::Int64: return read_scalar<std::int64_t>(in);
    case ValueType::Float32: return static_cast<double>(read_scalar<float>(in));
    case ValueType::Float64: return read_scalar<double>(in);
    case ValueType::Bool: return read_scalar<std::uint8_t>(in) != 0;
    case ValueType::String: return read_string(in);
    case ValueType::Array: {
        const auto element_type = static_cast<ValueType>(read_scalar<std::uint32_t>(in));
        const auto count = read_scalar<std::uint64_t>(in);
        if (count > 5'000'000) throw std::runtime_error("array GGUF excede limite de 5 milhoes de itens");
        if (element_type == ValueType::String) {
            std::vector<std::string> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) values.push_back(read_string(in));
            return values;
        }
        if (element_type == ValueType::Float32 || element_type == ValueType::Float64) {
            std::vector<double> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i)
                values.push_back(element_type == ValueType::Float32
                    ? static_cast<double>(read_scalar<float>(in)) : read_scalar<double>(in));
            return values;
        }
        if (element_type == ValueType::Int8 || element_type == ValueType::Int16 ||
            element_type == ValueType::Int32 || element_type == ValueType::Int64) {
            std::vector<std::int64_t> values;
            values.reserve(static_cast<std::size_t>(count));
            for (std::uint64_t i = 0; i < count; ++i) {
                switch (element_type) {
                case ValueType::Int8: values.push_back(read_scalar<std::int8_t>(in)); break;
                case ValueType::Int16: values.push_back(read_scalar<std::int16_t>(in)); break;
                case ValueType::Int32: values.push_back(read_scalar<std::int32_t>(in)); break;
                case ValueType::Int64: values.push_back(read_scalar<std::int64_t>(in)); break;
                default: break;
                }
            }
            return values;
        }
        if (element_type == ValueType::Array) throw std::runtime_error("array de arrays GGUF nao suportado");
        (void)type_size(element_type);
        std::vector<std::uint64_t> values;
        values.reserve(static_cast<std::size_t>(count));
        for (std::uint64_t i = 0; i < count; ++i) {
            switch (element_type) {
            case ValueType::UInt8: values.push_back(read_scalar<std::uint8_t>(in)); break;
            case ValueType::Int8: case ValueType::Int16: case ValueType::Int32: case ValueType::Int64:
                throw std::runtime_error("signed GGUF array dispatch failed");
            case ValueType::UInt16: values.push_back(read_scalar<std::uint16_t>(in)); break;
            case ValueType::UInt32: values.push_back(read_scalar<std::uint32_t>(in)); break;
            case ValueType::UInt64: values.push_back(read_scalar<std::uint64_t>(in)); break;
            case ValueType::Bool: values.push_back(read_scalar<std::uint8_t>(in) != 0); break;
            default: throw std::runtime_error("tipo de array GGUF nao suportado");
            }
        }
        return values;
    }
    }
    throw std::runtime_error("tipo de metadado GGUF desconhecido");
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0)
        throw std::runtime_error("alinhamento GGUF invalido");
    if (value > std::numeric_limits<std::uint64_t>::max() - (alignment - 1))
        throw std::runtime_error("alinhamento GGUF excede limite");
    return (value + alignment - 1) & ~(alignment - 1);
}

} // namespace

const MetadataValue* GgufInfo::find_metadata(const std::string& key) const {
    const auto it = std::find_if(metadata.begin(), metadata.end(), [&](const auto& entry) { return entry.first == key; });
    return it == metadata.end() ? nullptr : &it->second;
}

GgufInfo read_gguf(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("nao foi possivel abrir: " + path.string());
    in.seekg(0, std::ios::end);
    const auto end = in.tellg();
    if (end < 0) throw std::runtime_error("nao foi possivel obter tamanho do arquivo");
    GgufInfo result;
    result.file_size = static_cast<std::uint64_t>(end);
    in.seekg(0);

    std::array<char, 4> magic{};
    in.read(magic.data(), magic.size());
    if (!in || std::memcmp(magic.data(), "GGUF", 4) != 0) throw std::runtime_error("assinatura GGUF invalida");
    result.version = read_scalar<std::uint32_t>(in);
    if (result.version < 2 || result.version > 3) throw std::runtime_error("versao GGUF nao suportada: " + std::to_string(result.version));
    const auto tensor_count = read_scalar<std::uint64_t>(in);
    const auto metadata_count = read_scalar<std::uint64_t>(in);
    if (tensor_count > 1'000'000 || metadata_count > 1'000'000) throw std::runtime_error("cabecalho GGUF excede limites seguros");

    for (std::uint64_t i = 0; i < metadata_count; ++i) {
        auto key = read_string(in);
        const auto type = static_cast<ValueType>(read_scalar<std::uint32_t>(in));
        result.metadata.emplace_back(std::move(key), read_value(in, type));
    }
    result.tensors.reserve(static_cast<std::size_t>(tensor_count));
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo tensor;
        tensor.name = read_string(in);
        const auto dimensions = read_scalar<std::uint32_t>(in);
        if (dimensions == 0 || dimensions > 4) throw std::runtime_error("numero de dimensoes de tensor GGUF invalido");
        for (std::uint32_t d = 0; d < dimensions; ++d) tensor.dimensions.push_back(read_scalar<std::uint64_t>(in));
        tensor.type = read_scalar<std::uint32_t>(in);
        tensor.relative_data_offset = read_scalar<std::uint64_t>(in);
        result.tensors.push_back(std::move(tensor));
    }
    auto data_start = in.tellg();
    if (data_start < 0) throw std::runtime_error("cabecalho GGUF invalido");
    std::uint64_t alignment = 32;
    for (const auto& [key, value] : result.metadata) {
        if (key == "general.alignment") {
            if (const auto* number = std::get_if<std::uint64_t>(&value)) alignment = *number;
        }
    }
    result.data_offset = align_up(static_cast<std::uint64_t>(data_start), alignment);
    if (result.data_offset > result.file_size) throw std::runtime_error("inicio dos dados alem do fim do arquivo");
    return result;
}

std::string metadata_to_string(const MetadataValue& value) {
    return std::visit([](const auto& item) -> std::string {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::string>) return item;
        else if constexpr (std::is_same_v<T, bool>) return item ? "true" : "false";
        else if constexpr (requires { item.size(); }) return "[" + std::to_string(item.size()) + " itens]";
        else { std::ostringstream out; out << item; return out.str(); }
    }, value);
}

std::string tensor_type_name(std::uint32_t type) {
    switch (type) {
    case 0: return "F32"; case 1: return "F16"; case 2: return "Q4_0"; case 3: return "Q4_1";
    case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0"; case 9: return "Q8_1";
    case 10: return "Q2_K"; case 11: return "Q3_K"; case 12: return "Q4_K"; case 13: return "Q5_K";
    case 14: return "Q6_K"; case 15: return "Q8_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS";
    case 18: return " IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL"; case 21: return "IQ3_S";
    case 22: return "IQ2_S"; case 23: return "IQ4_XS"; case 24: return "I8"; case 25: return "I16";
    case 26: return "I32"; case 27: return "I64"; case 28: return "F64"; case 29: return "IQ1_M";
    case 30: return "BF16"; case 31: return "Q4_0_4_4"; case 32: return "Q4_0_4_8"; case 33: return "Q4_0_8_8";
    case 34: return "TQ1_0"; case 35: return "TQ2_0"; case 36: return "IQ4_NL_4_4";
    case 37: return "IQ4_NL_4_8"; case 38: return "IQ4_NL_8_8";
    default: return "type#" + std::to_string(type);
    }
}

} // namespace ynix_ai_engine
