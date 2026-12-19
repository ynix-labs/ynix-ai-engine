#pragma once

#include "ynix_ai_engine/runtime.hpp"

namespace ynix_ai_engine::detail {

void validate_generation_options(const GenerationOptions& options);
std::uint32_t choose_token(std::span<const float> logits, const GenerationOptions& options,
                           std::mt19937_64& random);

} // namespace ynix_ai_engine::detail
