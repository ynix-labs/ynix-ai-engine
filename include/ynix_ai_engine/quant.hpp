#pragma once

#include <cstddef>
#include <span>

namespace ynix_ai_engine {

// Decode one GGML quantization block into 256 single-precision values.
void dequantize_q4_k(std::span<const std::byte> block, std::span<float, 256> output);
void dequantize_q6_k(std::span<const std::byte> block, std::span<float, 256> output);

} // namespace ynix_ai_engine
