#include "ynix_ai_engine/ops.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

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

} // namespace ynix_ai_engine
