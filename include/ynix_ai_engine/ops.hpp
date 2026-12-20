#pragma once

#include <span>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace ynix_ai_engine {

void cpu_rms_norm(std::span<float> values, std::span<const float> weights, float epsilon);
void cpu_silu(std::span<float> values);
void cpu_softmax(std::span<float> values);
void cpu_rope(std::span<float> values, std::size_t head_count, std::size_t head_dimension,
              std::uint64_t position, float frequency_base);

class CpuKvCache {
public:
    CpuKvCache(std::size_t layer_count, std::size_t max_context,
               std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension);
    void append_and_attend(std::size_t layer, std::size_t position,
                           std::span<const float> query,
                           std::span<const float> key,
                           std::span<const float> value,
                           std::span<float> output);
    void append(std::size_t layer, std::size_t position,
                std::span<const float> key, std::span<const float> value);
    void attend(std::size_t layer, std::size_t position,
                std::span<const float> query, std::span<float> output);
    std::size_t context_length(std::size_t layer) const;
    void clear();
private:
    struct Layer {
        std::vector<float> keys;
        std::vector<float> values;
    };
    std::size_t max_context_;
    std::size_t query_heads_;
    std::size_t kv_heads_;
    std::size_t head_dimension_;
    std::vector<Layer> layers_;
    std::vector<float> scores_;
};

} // namespace ynix_ai_engine
