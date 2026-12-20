#include "ynix_ai_engine/ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <limits>

namespace ynix_ai_engine {

void cpu_rms_norm(std::span<float> values, std::span<const float> weights, float epsilon) {
    if (values.empty() || values.size() != weights.size())
        throw std::invalid_argument("RMSNorm exige vetores nao vazios e de mesmo tamanho");
    if (!(epsilon > 0.0f)) throw std::invalid_argument("epsilon de RMSNorm precisa ser positivo");
    float sum_squares = 0.0f;
    for (const float value : values) sum_squares += value * value;
    const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(values.size()) + epsilon);
    for (std::size_t i = 0; i < values.size(); ++i) values[i] = values[i] * scale * weights[i];
}

void cpu_silu(std::span<float> values) {
    for (auto& value : values) value /= 1.0f + std::exp(-value);
}

void cpu_softmax(std::span<float> values) {
    if (values.empty()) throw std::invalid_argument("softmax exige vetor nao vazio");
    const float max_value = *std::max_element(values.begin(), values.end());
    float denominator = 0.0f;
    for (auto& value : values) { value = std::exp(value - max_value); denominator += value; }
    for (auto& value : values) value /= denominator;
}

void cpu_rope(std::span<float> values, std::size_t head_count, std::size_t head_dimension,
              std::uint64_t position, float frequency_base) {
    if (head_count == 0 || head_dimension == 0 || head_dimension % 2 != 0 ||
        values.size() != head_count * head_dimension)
        throw std::invalid_argument("dimensoes invalidas para RoPE");
    if (!(frequency_base > 0.0f)) throw std::invalid_argument("frequency_base precisa ser positivo");
    const auto half = head_dimension / 2;
    // RoPE frequencies depend on the position and pair index, not on the head.
    // Compute each transcendental pair once and reuse it across every head.
    for (std::size_t i = 0; i < half; ++i) {
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dimension);
        const float angle = static_cast<float>(position) / std::pow(frequency_base, exponent);
        const float cosine = std::cos(angle);
        const float sine = std::sin(angle);
        for (std::size_t head = 0; head < head_count; ++head) {
            const auto base = head * head_dimension;
            const float first = values[base + i];
            const float second = values[base + i + half];
            values[base + i] = first * cosine - second * sine;
            values[base + i + half] = first * sine + second * cosine;
        }
    }
}

CpuKvCache::CpuKvCache(std::size_t layer_count, std::size_t max_context,
                       std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension)
    : max_context_(max_context), query_heads_(query_heads), kv_heads_(kv_heads),
      head_dimension_(head_dimension), layers_(layer_count) {
    if (layer_count == 0 || max_context == 0 || query_heads == 0 || kv_heads == 0 || head_dimension == 0)
        throw std::invalid_argument("configuracao KV cache nao pode conter dimensao zero");
    if (query_heads % kv_heads != 0)
        throw std::invalid_argument("GQA exige que query_heads seja multiplo de kv_heads");
    if (kv_heads > std::numeric_limits<std::size_t>::max() / head_dimension)
        throw std::invalid_argument("dimensao KV excede limite");
    // Reserve only an initial decode window. Reserving max_context for every
    // layer would eagerly commit several GiB on typical models.
    constexpr std::size_t initial_context_window = 64;
    const auto initial_tokens = std::min(max_context, initial_context_window);
    const auto kv_width = kv_heads_ * head_dimension_;
    if (initial_tokens > std::numeric_limits<std::size_t>::max() / kv_width)
        throw std::invalid_argument("janela inicial do KV cache excede limite");
    for (auto& layer : layers_) {
        layer.keys.reserve(initial_tokens * kv_width);
        layer.values.reserve(initial_tokens * kv_width);
    }
    scores_.reserve(max_context_);
}

void CpuKvCache::append_and_attend(std::size_t layer_index, std::size_t position,
                                   std::span<const float> query,
                                   std::span<const float> key,
                                   std::span<const float> value,
                                   std::span<float> output) {
    append(layer_index, position, key, value);
    attend(layer_index, position, query, output);
}

void CpuKvCache::append(std::size_t layer_index, std::size_t position,
                        std::span<const float> key, std::span<const float> value) {
    if (layer_index >= layers_.size()) throw std::out_of_range("indice de camada KV fora do cache");
    if (position >= max_context_) throw std::out_of_range("contexto excede capacidade do KV cache");
    const auto kv_width = kv_heads_ * head_dimension_;
    if (key.size() != kv_width || value.size() != kv_width)
        throw std::invalid_argument("largura de Q/K/V nao corresponde a configuracao GQA");
    auto& layer = layers_[layer_index];
    const auto current_length = layer.keys.size() / kv_width;
    if (current_length != position)
        throw std::invalid_argument("KV cache exige posicoes sequenciais por camada (layer=" +
            std::to_string(layer_index) + ", atual=" + std::to_string(current_length) +
            ", solicitado=" + std::to_string(position) + ")");
    layer.keys.insert(layer.keys.end(), key.begin(), key.end());
    layer.values.insert(layer.values.end(), value.begin(), value.end());
}

void CpuKvCache::attend(std::size_t layer_index, std::size_t position,
                        std::span<const float> query, std::span<float> output) {
    if (layer_index >= layers_.size()) throw std::out_of_range("indice de camada KV fora do cache");
    if (position >= max_context_) throw std::out_of_range("contexto excede capacidade do KV cache");
    const auto query_width = query_heads_ * head_dimension_;
    const auto kv_width = kv_heads_ * head_dimension_;
    if (query.size() != query_width || output.size() != query_width)
        throw std::invalid_argument("largura de Q nao corresponde a configuracao GQA");
    auto& layer = layers_[layer_index];
    if (layer.keys.size() < (position + 1) * kv_width || layer.values.size() < layer.keys.size())
        throw std::invalid_argument("KV cache nao contem todo o prefixo causal solicitado");

    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dimension_));
    const std::size_t heads_per_kv = query_heads_ / kv_heads_;
    scores_.resize(position + 1);
    for (std::size_t head = 0; head < query_heads_; ++head) {
        const auto kv_head = head / heads_per_kv;
        const auto q_offset = head * head_dimension_;
        const auto kv_offset = kv_head * head_dimension_;
        for (std::size_t token = 0; token <= position; ++token) {
            const auto token_offset = token * kv_width + kv_offset;
            float dot = 0.0f;
            for (std::size_t i = 0; i < head_dimension_; ++i)
                dot += query[q_offset + i] * layer.keys[token_offset + i];
            scores_[token] = dot * scale;
        }
        cpu_softmax(scores_);
        std::fill(output.begin() + static_cast<std::ptrdiff_t>(q_offset),
                  output.begin() + static_cast<std::ptrdiff_t>(q_offset + head_dimension_), 0.0f);
        for (std::size_t token = 0; token <= position; ++token) {
            const auto token_offset = token * kv_width + kv_offset;
            for (std::size_t i = 0; i < head_dimension_; ++i)
                output[q_offset + i] += scores_[token] * layer.values[token_offset + i];
        }
    }
}

std::size_t CpuKvCache::context_length(std::size_t layer) const {
    if (layer >= layers_.size()) throw std::out_of_range("indice de camada KV fora do cache");
    const auto kv_width = kv_heads_ * head_dimension_;
    return layers_[layer].keys.size() / kv_width;
}

void CpuKvCache::clear() {
    for (auto& layer : layers_) {
        layer.keys.clear();
        layer.values.clear();
    }
}

} // namespace ynix_ai_engine
