#pragma once

#include "ynix_ai_engine/model.hpp"
#include "ynix_ai_engine/ops.hpp"
#include "ynix_ai_engine/tokenizer.hpp"

#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace ynix_ai_engine {

struct QwenConfig {
    std::size_t hidden_size{};
    std::size_t layer_count{};
    std::size_t query_heads{};
    std::size_t kv_heads{};
    std::size_t head_dimension{};
    std::size_t context_length{};
    float rope_frequency_base{1000000.0f};
    float rms_norm_epsilon{1e-6f};
    std::string architecture;
};

// Incremental, one-token-at-a-time CPU forward path for Qwen2/Qwen3 GGUF.
class QwenRuntime {
public:
    explicit QwenRuntime(const std::filesystem::path& model_path,
                         std::size_t context_length = 4096);

    const QwenConfig& config() const noexcept { return config_; }
    const GgufTokenizer& tokenizer() const noexcept { return tokenizer_; }
    std::vector<float> forward_token(std::uint32_t token_id, std::size_t position);

private:
    MappedGguf model_;
    GgufTokenizer tokenizer_;
    QwenConfig config_;
    CpuKvCache kv_cache_;
    std::unordered_map<std::string, const TensorInfo*> tensors_;

    const TensorInfo& tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const;
    std::vector<float> vector(const std::string& name) const;
    std::vector<float> matvec(const std::string& name, std::span<const float> input) const;
};

} // namespace ynix_ai_engine
