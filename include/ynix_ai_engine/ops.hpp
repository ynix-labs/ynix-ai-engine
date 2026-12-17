#pragma once

#include <span>

namespace ynix_ai_engine {

void cpu_rms_norm(std::span<float> values, std::span<const float> weights, float epsilon);
void cpu_silu(std::span<float> values);
void cpu_softmax(std::span<float> values);

} // namespace ynix_ai_engine
