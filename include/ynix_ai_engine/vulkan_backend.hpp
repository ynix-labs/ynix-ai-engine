#pragma once

#include "ynix_ai_engine/gguf.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ynix_ai_engine {

inline constexpr std::size_t max_vulkan_prefill_token_batch = 512;

struct VulkanMatVecRequest {
    const TensorInfo* tensor{};
    std::span<const std::byte> weights;
};

struct VulkanQkvAttentionResult {
    std::vector<float> output;
    std::vector<float> key;
    std::vector<float> value;
};

struct VulkanFfnRequest {
    std::span<const float> residual;
    std::span<const float> norm_weights;
    std::array<VulkanMatVecRequest, 3> projections;
    float rms_norm_epsilon{1e-6f};
};

struct VulkanDecodeLayerRequest {
    std::size_t layer{};
    std::array<VulkanMatVecRequest, 3> qkv_projections{};
    std::span<const float> attention_norm;
    std::span<const float> q_norm;
    std::span<const float> k_norm;
    std::span<const float> q_bias;
    std::span<const float> k_bias;
    std::span<const float> v_bias;
    const TensorInfo* output_projection{};
    std::span<const std::byte> output_weights;
    std::span<const float> ffn_norm;
    std::array<VulkanMatVecRequest, 3> ffn_projections{};
};

struct VulkanDecodeChainResult {
    std::vector<float> output;
    std::vector<float> logits;
    std::vector<std::vector<float>> keys;
    std::vector<std::vector<float>> values;
    std::vector<std::vector<float>> layer_outputs;
};

struct VulkanComputeShaderStatistics {
    std::uint32_t vgprs{};
    std::uint32_t sgprs{};
    std::size_t lds_bytes{};
    std::size_t scratch_bytes{};
    std::array<std::uint32_t, 3> workgroup_size{};
};

class VulkanBackend {
public:
    // A zero budget selects 75% of currently available device-local budget for cached weights.
    explicit VulkanBackend(std::size_t weight_cache_budget_bytes = 0);
    ~VulkanBackend();
    VulkanBackend(const VulkanBackend&) = delete;
    VulkanBackend& operator=(const VulkanBackend&) = delete;

    const std::string& device_name() const noexcept;
    std::size_t device_local_memory_bytes() const noexcept;
    std::size_t device_local_memory_budget_bytes() const noexcept;
    std::size_t device_local_memory_usage_bytes() const noexcept;
    std::size_t available_device_local_memory_bytes() const noexcept;
    bool memory_budget_extension_supported() const noexcept;
    std::optional<VulkanComputeShaderStatistics> quantized_gemv_shader_statistics(
        bool prefill_pipeline = false) const noexcept;
    std::size_t weight_cache_budget_bytes() const noexcept;
    std::size_t cached_weight_bytes() const noexcept;
    std::size_t peak_device_local_allocation_bytes() const noexcept;
    std::size_t queue_submission_count() const noexcept;
    std::size_t fence_wait_count() const noexcept;
    std::size_t weight_upload_submission_count() const noexcept;
    void reset_submission_counters() noexcept;
    void reset_kv_cache() noexcept;

    // Returns no value for unsupported tensor types or an allocation failure;
    // callers can then use the CPU implementation.
    std::optional<std::vector<float>> try_matvec(const TensorInfo& tensor,
                                                 std::span<const std::byte> weights,
                                                 std::span<const float> input);
    // Executes up to three independent projections sharing the same input
    // vector in one Vulkan queue submission.
    std::optional<std::vector<std::vector<float>>> try_matvec_batch(
        std::span<const VulkanMatVecRequest> requests,
        std::span<const float> input);
    // Applies up to three projections to token-major activations in one submission.
    // Each returned vector is token-major and has token_count * output_width values.
    std::optional<std::vector<std::vector<float>>> try_matvec_token_batch(
        std::span<const VulkanMatVecRequest> requests,
        std::span<const float> token_major_inputs,
        std::size_t token_count,
        std::size_t input_width);

    // Appends already-normalized/rotated Q/K/V tokens to a device-local KV
    // cache and runs causal GQA attention plus O projection in one submit.
    // When ffn is supplied, it also runs residual/RMSNorm and the complete MLP.
    std::optional<std::vector<float>> try_attention_output_batch(
        std::size_t layer, std::size_t position, std::size_t max_context, std::size_t token_count,
        std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
        std::span<const float> queries, std::span<const float> keys, std::span<const float> values,
        const TensorInfo& output_projection, std::span<const std::byte> output_weights,
        const VulkanFfnRequest* ffn = nullptr);

    // Decode path: Q/K/V projections, QK normalization, RoPE, KV append,
    // causal attention and O projection share one command submission.
    std::optional<VulkanQkvAttentionResult> try_qkv_attention_output(
        std::size_t layer, std::size_t position, std::size_t max_context, std::size_t token_count,
        std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
        float rms_norm_epsilon, float rope_frequency_base,
        std::span<const VulkanMatVecRequest> qkv_projections,
        std::span<const float> normalized_input,
        std::span<const float> q_norm, std::span<const float> k_norm,
        std::span<const float> q_bias, std::span<const float> k_bias, std::span<const float> v_bias,
        const TensorInfo& output_projection, std::span<const std::byte> output_weights,
        const VulkanFfnRequest* ffn = nullptr);

    // Keeps the hidden state device-local across consecutive Qwen2/Qwen3 layers,
    // then reads back the final state and KV shadow entries for the chain.
    std::optional<VulkanDecodeChainResult> try_qwen_decode_chain(
        std::size_t position, std::size_t max_context,
        std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
        float rms_norm_epsilon, float rope_frequency_base,
        std::span<const float> first_residual,
        std::span<const VulkanDecodeLayerRequest> layers,
        bool calculate_logits = false,
        std::span<const float> output_norm = {},
        const VulkanMatVecRequest* logits_projection = nullptr,
        bool capture_layer_outputs = false);

    // Runs gate/up projections, SwiGLU activation, and down for one or more token rows
    // in a single queue submission.
    std::optional<std::vector<float>> try_swiglu_down(
        const TensorInfo& gate, std::span<const std::byte> gate_weights,
        const TensorInfo& up, std::span<const std::byte> up_weights,
        const TensorInfo& down, std::span<const std::byte> down_weights,
        std::span<const float> token_major_input,
        std::size_t token_count = 1);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ynix_ai_engine
