#pragma once
#include "quantized_gemv_spirv.hpp"
namespace ynix_ai_engine::detail {
inline constexpr auto& quantized_gemv_prefill_spirv = quantized_gemv_spirv;
inline constexpr std::uint32_t quantized_gemv_prefill_output_row_tile = 1;
}
