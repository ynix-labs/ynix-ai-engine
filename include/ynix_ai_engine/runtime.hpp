#pragma once

#include "ynix_ai_engine/model.hpp"
#include "ynix_ai_engine/ops.hpp"
#include "ynix_ai_engine/tokenizer.hpp"
#include "ynix_ai_engine/vulkan_backend.hpp"

#include <filesystem>
#include <functional>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <random>
#include <span>
#include <string_view>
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
    std::size_t linear_key_heads{};
    std::size_t linear_value_heads{};
    std::size_t linear_head_dimension{};
    std::size_t linear_value_dimension{};
    std::size_t rotary_dimension_count{};
    std::size_t linear_conv_kernel{};
    std::size_t full_attention_interval{};
    float rope_frequency_base{1000000.0f};
    float rms_norm_epsilon{1e-6f};
    std::string architecture;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct GenerationOptions {
    std::size_t max_tokens{32};
    float temperature{0.0f};
    std::size_t top_k{40};
    float top_p{0.95f};
    std::uint64_t seed{0};
};

struct GenerationResult {
    std::string text;
    std::vector<std::uint32_t> token_ids;
    std::string finish_reason{"length"};
    std::size_t prompt_tokens{};
    double prefill_seconds{};
    double decode_seconds{};
    std::size_t gpu_batch_submissions{};
    std::size_t gpu_fused_mlp_submissions{};
    std::size_t gpu_single_matvec_calls{};
    std::size_t cpu_matvec_fallbacks{};
    std::size_t gpu_attention_batches{};
    std::size_t cpu_attention_tokens{};
    std::size_t gpu_attention_tokens{};
    std::size_t vulkan_queue_submissions{};
    std::size_t vulkan_fence_waits{};
    std::size_t vulkan_weight_upload_submissions{};
    std::size_t prefill_vulkan_queue_submissions{};
    std::size_t prefill_vulkan_fence_waits{};
    std::size_t decode_vulkan_queue_submissions{};
    std::size_t decode_vulkan_fence_waits{};
    std::size_t decode_forward_tokens{};
};

struct IncrementalDecodeDiagnostics {
    std::vector<float> logits;
    std::vector<std::vector<float>> layer_outputs;
};

struct ProjectionComparison {
    std::string tensor_name;
    std::size_t values{};
    double max_absolute_error{};
    double rmse{};
};

std::string format_chat_prompt(const std::vector<ChatMessage>& messages, const GgufInfo& model);

// Batched prompt prefill and incremental decode for Qwen2/Qwen3 GGUF, with CPU fallback.
class QwenRuntime {
public:
    explicit QwenRuntime(const std::filesystem::path& model_path,
                         std::size_t context_length = 4096,
                         std::size_t gpu_weight_budget_bytes = 0);

    const QwenConfig& config() const noexcept { return config_; }
    const GgufTokenizer& tokenizer() const noexcept { return tokenizer_; }
    const GgufInfo& model_info() const noexcept { return model_.info(); }
    std::vector<float> forward_token(std::uint32_t token_id, std::size_t position,
                                     bool calculate_logits = true);
    std::vector<float> evaluate_prompt(const std::vector<ChatMessage>& messages);
    std::vector<float> evaluate_raw_prompt(std::string_view prompt,
                                          std::span<const std::uint32_t> suffix_token_ids = {});
    IncrementalDecodeDiagnostics evaluate_incremental_raw_prompt(
        std::string_view prompt, std::span<const std::uint32_t> suffix_token_ids);
    std::vector<ProjectionComparison> diagnose_first_layer_qkv(std::uint32_t token_id) const;
    bool vulkan_available() const noexcept { return static_cast<bool>(vulkan_); }
    std::size_t gpu_cached_weight_bytes() const noexcept;
    std::size_t gpu_peak_device_local_allocation_bytes() const noexcept;
    std::optional<VulkanComputeShaderStatistics> gpu_quantized_shader_statistics(
        bool prefill_pipeline = false) const noexcept;
    GenerationResult generate(const std::vector<ChatMessage>& messages,
                              const GenerationOptions& options = {},
                              const std::function<void(std::string_view)>& on_token = {});
    void reset();

private:
    MappedGguf model_;
    GgufTokenizer tokenizer_;
    QwenConfig config_;
    CpuKvCache kv_cache_;
    std::unique_ptr<VulkanBackend> vulkan_;
    std::unordered_map<std::string, const TensorInfo*> tensors_;
    struct RecurrentLayerState {
        std::vector<float> convolution;
        std::vector<float> delta_state;
    };
    std::vector<RecurrentLayerState> recurrent_states_;
    mutable std::size_t gpu_batch_submissions_{};
    mutable std::size_t gpu_fused_mlp_submissions_{};
    mutable std::size_t gpu_single_matvec_calls_{};
    mutable std::size_t cpu_matvec_fallbacks_{};
    mutable std::size_t gpu_attention_batches_{};
    mutable std::size_t cpu_attention_tokens_{};
    mutable std::size_t gpu_attention_tokens_{};
    bool gpu_attention_preferred_{true};
    std::size_t gpu_attention_context_capacity_{};
    bool capture_decode_layer_outputs_{};
    std::vector<std::vector<float>> decode_layer_outputs_;

    const TensorInfo& tensor(const std::string& name) const;
    bool has_tensor(const std::string& name) const;
    std::vector<float> vector(const std::string& name) const;
    std::vector<float> matvec(const std::string& name, std::span<const float> input) const;
    std::vector<std::vector<float>> matvec_batch(const std::vector<std::string>& names,
                                                std::span<const float> input) const;
    std::vector<std::vector<float>> matvec_token_batch(const std::vector<std::string>& names,
                                                      std::span<const float> inputs,
                                                      std::size_t token_count,
                                                      std::size_t input_width) const;
    std::vector<float> forward_prompt_tokens(std::span<const std::uint32_t> token_ids);
    std::vector<float> matvec_swiglu_down(const std::string& prefix,
                                          std::span<const float> input) const;
    std::vector<float> forward_qwen35_recurrent(std::size_t layer, std::span<const float> normalized);
    std::vector<float> forward_qwen35_attention(std::size_t layer, std::size_t position,
                                               std::span<const float> normalized);
};

} // namespace ynix_ai_engine
