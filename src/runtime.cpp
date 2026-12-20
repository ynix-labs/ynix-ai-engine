#include "ynix_ai_engine/runtime.hpp"
#include "ynix_ai_engine/cpu.hpp"
#include "sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace ynix_ai_engine {
namespace {

std::uint64_t read_integer(const GgufInfo& info, const std::string& key, std::uint64_t fallback = 0) {
    const auto* value = info.find_metadata(key);
    if (const auto* integer = value ? std::get_if<std::uint64_t>(value) : nullptr) return *integer;
    if (const auto* integer = value ? std::get_if<std::int64_t>(value) : nullptr; integer && *integer >= 0)
        return static_cast<std::uint64_t>(*integer);
    return fallback;
}

float read_float(const GgufInfo& info, const std::string& key, float fallback) {
    const auto* value = info.find_metadata(key);
    if (const auto* number = value ? std::get_if<double>(value) : nullptr) return static_cast<float>(*number);
    if (const auto* integer = value ? std::get_if<std::uint64_t>(value) : nullptr) return static_cast<float>(*integer);
    if (const auto* integer = value ? std::get_if<std::int64_t>(value) : nullptr) return static_cast<float>(*integer);
    return fallback;
}

std::string read_string(const GgufInfo& info, const std::string& key) {
    const auto* value = info.find_metadata(key);
    if (const auto* string = value ? std::get_if<std::string>(value) : nullptr) return *string;
    return {};
}

std::string sanitize_utf8_prefix(std::string_view bytes, bool final, std::size_t& consumed) {
    constexpr std::string_view replacement = "\xEF\xBF\xBD";
    std::string output;
    std::size_t cursor = 0;
    while (cursor < bytes.size()) {
        const auto lead = static_cast<unsigned char>(bytes[cursor]);
        const std::size_t width = lead <= 0x7f ? 1 : lead >= 0xc2 && lead <= 0xdf ? 2
            : lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
        if (width == 0) { output += replacement; ++cursor; continue; }
        if (cursor + width > bytes.size()) {
            if (!final) break;
            // A token limit or end-of-stream can split a valid multibyte
            // character. Do not expose a replacement glyph for that tail.
            cursor = bytes.size();
            break;
        }
        bool valid = true;
        for (std::size_t offset = 1; valid && offset < width; ++offset)
            valid = (static_cast<unsigned char>(bytes[cursor + offset]) & 0xc0) == 0x80;
        if (valid && width == 3) {
            const auto second = static_cast<unsigned char>(bytes[cursor + 1]);
            valid = !((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0));
        }
        if (valid && width == 4) {
            const auto second = static_cast<unsigned char>(bytes[cursor + 1]);
            valid = !((lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90));
        }
        if (valid) {
            output.append(bytes.substr(cursor, width));
            cursor += width;
        } else {
            output += replacement;
            ++cursor;
        }
    }
    consumed = cursor;
    return output;
}

QwenConfig read_config(const GgufInfo& info, std::size_t context_length) {
    QwenConfig config;
    config.architecture = read_string(info, "general.architecture");
    if (config.architecture != "qwen2" && config.architecture != "qwen3" && config.architecture != "qwen35")
        throw std::runtime_error("arquitetura nao suportada: " + config.architecture);
    const auto prefix = config.architecture + ".";
    config.hidden_size = static_cast<std::size_t>(read_integer(info, prefix + "embedding_length"));
    config.layer_count = static_cast<std::size_t>(read_integer(info, prefix + "block_count"));
    config.query_heads = static_cast<std::size_t>(read_integer(info, prefix + "attention.head_count"));
    config.kv_heads = static_cast<std::size_t>(read_integer(info, prefix + "attention.head_count_kv", config.query_heads));
    config.rope_frequency_base = read_float(info, prefix + "rope.freq_base", 1000000.0f);
    config.rms_norm_epsilon = read_float(info, prefix + "attention.layer_norm_rms_epsilon", 1e-6f);
    if (config.architecture == "qwen35") {
        config.linear_key_heads = static_cast<std::size_t>(read_integer(info, prefix + "ssm.group_count"));
        config.linear_head_dimension = static_cast<std::size_t>(read_integer(info, prefix + "ssm.state_size"));
        config.linear_conv_kernel = static_cast<std::size_t>(read_integer(info, prefix + "ssm.conv_kernel"));
        config.full_attention_interval = static_cast<std::size_t>(read_integer(info, prefix + "full_attention_interval", 4));
        config.rotary_dimension_count = static_cast<std::size_t>(read_integer(info, prefix + "rope.dimension_count", 64));
        const auto value_norm = std::find_if(info.tensors.begin(), info.tensors.end(),
            [](const TensorInfo& item) { return item.name == "blk.0.ssm_norm.weight"; });
        if (value_norm == info.tensors.end() || value_norm->dimensions.empty())
            throw std::runtime_error("tensor ssm_norm do Qwen3.5 nao informa a largura por cabeca");
        config.linear_value_dimension = static_cast<std::size_t>(value_norm->dimensions[0]);
        const auto inner_size = static_cast<std::size_t>(read_integer(info, prefix + "ssm.inner_size"));
        if (config.linear_value_dimension == 0 || inner_size % config.linear_value_dimension != 0)
            throw std::runtime_error("dimensoes invalidas para as cabecas de valor Qwen3.5");
        config.linear_value_heads = inner_size / config.linear_value_dimension;
        config.rope_frequency_base = read_float(info, prefix + "rope.freq_base", 10000000.0f);
    }
    config.context_length = std::min(context_length, static_cast<std::size_t>(read_integer(info, prefix + "context_length", context_length)));
    if (config.hidden_size == 0 || config.layer_count == 0 || config.query_heads == 0 || config.kv_heads == 0)
        throw std::runtime_error("metadados GGUF incompletos para " + config.architecture);
    return config;
}

std::size_t read_head_dimension(const GgufInfo& info, const QwenConfig& config) {
    const auto q = std::find_if(info.tensors.begin(), info.tensors.end(),
        [](const TensorInfo& item) { return item.name.ends_with(".attn_q.weight"); });
    const auto k = std::find_if(info.tensors.begin(), info.tensors.end(),
        [](const TensorInfo& item) { return item.name.ends_with(".attn_k.weight"); });
    if (q == info.tensors.end() || k == info.tensors.end() || q->dimensions.size() < 2 || k->dimensions.size() < 2)
        throw std::runtime_error("projecoes Q/K ausentes ou invalidas");
    const auto q_width = static_cast<std::size_t>(q->dimensions[1]);
    const auto k_width = static_cast<std::size_t>(k->dimensions[1]);
    const auto q_projection_width = config.architecture == "qwen35" ? q_width / 2 : q_width;
    if (q_projection_width % config.query_heads != 0 || k_width % config.kv_heads != 0 ||
        q_projection_width / config.query_heads != k_width / config.kv_heads)
        throw std::runtime_error("dimensoes de Q/K nao correspondem as cabecas declaradas");
    return q_projection_width / config.query_heads;
}

std::string unescape_template_literal(std::string_view literal) {
    std::string value;
    value.reserve(literal.size());
    for (std::size_t i = 0; i < literal.size(); ++i) {
        if (literal[i] != '\\' || i + 1 == literal.size()) {
            value.push_back(literal[i]);
            continue;
        }
        const char escaped = literal[++i];
        switch (escaped) {
        case 'n': value.push_back('\n'); break;
        case 'r': value.push_back('\r'); break;
        case 't': value.push_back('\t'); break;
        case '\\': value.push_back('\\'); break;
        case '\'': value.push_back('\''); break;
        case '"': value.push_back('"'); break;
        default: value.push_back('\\'); value.push_back(escaped); break;
        }
    }
    return value;
}

std::string default_system_message(const GgufInfo& model) {
    const auto* value = model.find_metadata("tokenizer.chat_template");
    const auto* chat_template = value ? std::get_if<std::string>(value) : nullptr;
    if (!chat_template) return {};
    constexpr std::string_view marker = "<|im_start|>system\\n";
    constexpr std::string_view end = "<|im_end|>\\n'";
    std::size_t cursor = 0;
    while ((cursor = chat_template->find(marker, cursor)) != std::string::npos) {
        const auto begin = cursor + marker.size();
        const auto finish = chat_template->find(end, begin);
        const auto expression_end = chat_template->find("}}", begin);
        cursor = begin;
        if (finish == std::string::npos || finish == begin || expression_end == std::string::npos ||
            finish > expression_end) continue;
        const auto literal = std::string_view(*chat_template).substr(begin, finish - begin);
        // Only extract a literal default. Qwen3's conditional system branch
        // concatenates messages[0].content here; interpreting that expression
        // as text silently changes the actual prompt sent to the model.
        if (literal.find("messages.") != std::string_view::npos ||
            literal.find(" + ") != std::string_view::npos ||
            literal.find("{{") != std::string_view::npos ||
            literal.find("{%") != std::string_view::npos) continue;
        return unescape_template_literal(literal);
    }
    return {};
}

std::string format_chat_body(const std::vector<ChatMessage>& messages, bool qwen35) {
    if (messages.empty()) throw std::invalid_argument("a conversa precisa ter ao menos uma mensagem");
    std::string prompt;
    for (const auto& message : messages) {
        if (message.role != "system" && message.role != "user" && message.role != "assistant")
            throw std::invalid_argument("papel de mensagem nao suportado: " + message.role);
        prompt += "<|im_start|>";
        prompt += message.role;
        prompt += '\n';
        prompt += message.content;
        prompt += "<|im_end|>\n";
    }
    prompt += qwen35 ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n";
    return prompt;
}

void qwen35_rms_norm(std::span<float> values, std::span<const float> weights, float epsilon, bool zero_centered) {
    if (values.empty() || values.size() != weights.size())
        throw std::invalid_argument("RMSNorm Qwen3.5 exige vetores de mesmo tamanho");
    double sum = 0.0;
    for (const auto value : values) sum += static_cast<double>(value) * value;
    const float scale = 1.0f / std::sqrt(static_cast<float>(sum / values.size()) + epsilon);
    for (std::size_t i = 0; i < values.size(); ++i)
        values[i] = values[i] * scale * (zero_centered ? 1.0f + weights[i] : weights[i]);
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float softplus(float x) { return x > 20.0f ? x : std::log1p(std::exp(x)); }

void qwen35_rope_partial(std::span<float> values, std::size_t heads, std::size_t head_dim,
                         std::size_t rotary_dim, std::size_t position, float base) {
    const std::size_t half = rotary_dim / 2;
    for (std::size_t i = 0; i < half; ++i) {
        const float angle = static_cast<float>(position) /
            std::pow(base, static_cast<float>(2 * i) / static_cast<float>(rotary_dim));
        const float c = std::cos(angle), s = std::sin(angle);
        for (std::size_t head = 0; head < heads; ++head) {
            const auto offset = head * head_dim;
            const float a = values[offset + i], b = values[offset + i + half];
            values[offset + i] = a * c - b * s;
            values[offset + i + half] = a * s + b * c;
        }
    }
}

} // namespace

std::string format_chat_prompt(const std::vector<ChatMessage>& messages, const GgufInfo& model) {
    if (messages.empty()) throw std::invalid_argument("a conversa precisa ter ao menos uma mensagem");
    auto effective = messages;
    if (effective.front().role != "system") {
        auto system = default_system_message(model);
        if (!system.empty()) effective.insert(effective.begin(), {"system", std::move(system)});
    }
    return format_chat_body(effective, read_string(model, "general.architecture") == "qwen35");
}

QwenRuntime::QwenRuntime(const std::filesystem::path& model_path, std::size_t context_length,
                         std::size_t gpu_weight_budget_bytes)
    : model_(model_path), tokenizer_(model_.info()), config_(read_config(model_.info(), context_length)),
      kv_cache_(config_.layer_count, config_.context_length, config_.query_heads,
                config_.kv_heads, read_head_dimension(model_.info(), config_)) {
    config_.head_dimension = read_head_dimension(model_.info(), config_);
    for (const auto& item : model_.info().tensors) tensors_.emplace(item.name, &item);
    if (config_.architecture == "qwen35") {
        recurrent_states_.resize(config_.layer_count);
        const auto conv_width = config_.linear_key_heads * config_.linear_head_dimension * 2 +
        config_.linear_value_heads * config_.linear_value_dimension;
        for (std::size_t layer = 0; layer < config_.layer_count; ++layer) {
            if (!has_tensor("blk." + std::to_string(layer) + ".ssm_a")) continue;
            recurrent_states_[layer].convolution.assign(conv_width * (config_.linear_conv_kernel - 1), 0.0f);
            recurrent_states_[layer].delta_state.assign(config_.linear_value_heads * config_.linear_head_dimension *
                config_.linear_value_dimension, 0.0f);
        }
    }
    try { vulkan_ = std::make_unique<VulkanBackend>(gpu_weight_budget_bytes); }
    catch (...) { vulkan_.reset(); }
}

std::size_t QwenRuntime::gpu_cached_weight_bytes() const noexcept {
    return vulkan_ ? vulkan_->cached_weight_bytes() : 0;
}

std::size_t QwenRuntime::gpu_peak_device_local_allocation_bytes() const noexcept {
    return vulkan_ ? vulkan_->peak_device_local_allocation_bytes() : 0;
}

std::optional<VulkanComputeShaderStatistics> QwenRuntime::gpu_quantized_shader_statistics(
    bool prefill_pipeline) const noexcept {
    return vulkan_ ? vulkan_->quantized_gemv_shader_statistics(prefill_pipeline) : std::nullopt;
}

const TensorInfo& QwenRuntime::tensor(const std::string& name) const {
    const auto found = tensors_.find(name);
    if (found == tensors_.end()) throw std::runtime_error("tensor GGUF ausente: " + name);
    return *found->second;
}

bool QwenRuntime::has_tensor(const std::string& name) const { return tensors_.contains(name); }

std::vector<float> QwenRuntime::vector(const std::string& name) const {
    const auto& item = tensor(name);
    return cpu_load_vector(item, model_.tensor_data(item));
}

std::vector<float> QwenRuntime::matvec(const std::string& name, std::span<const float> input) const {
    const auto& item = tensor(name);
    const auto data = model_.tensor_data(item);
    if (vulkan_) {
        if (auto output = vulkan_->try_matvec(item, data, input)) {
            ++gpu_single_matvec_calls_;
            return std::move(*output);
        }
    }
    ++cpu_matvec_fallbacks_;
    return cpu_matvec(item, data, input);
}

std::vector<std::vector<float>> QwenRuntime::matvec_batch(
    const std::vector<std::string>& names, std::span<const float> input) const {
    if (vulkan_ && !names.empty() && names.size() <= 3) {
        std::vector<VulkanMatVecRequest> requests;
        requests.reserve(names.size());
        for (const auto& name : names) {
            const auto& item = tensor(name);
            requests.push_back({&item, model_.tensor_data(item)});
        }
        if (auto outputs = vulkan_->try_matvec_batch(requests, input)) {
            ++gpu_batch_submissions_;
            return std::move(*outputs);
        }
    }

    std::vector<std::vector<float>> outputs(names.size());
    std::vector<CpuMatVecRequest> cpu_requests;
    std::vector<std::size_t> cpu_output_indices;
    cpu_requests.reserve(names.size());
    cpu_output_indices.reserve(names.size());
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto& item = tensor(names[i]);
        const auto data = model_.tensor_data(item);
        if (vulkan_) {
            if (auto output = vulkan_->try_matvec(item, data, input)) {
                ++gpu_single_matvec_calls_;
                outputs[i] = std::move(*output);
                continue;
            }
        }
        cpu_requests.push_back({&item, data});
        cpu_output_indices.push_back(i);
    }
    if (!cpu_requests.empty()) {
        auto cpu_outputs = cpu_matvec_batch(cpu_requests, input);
        cpu_matvec_fallbacks_ += cpu_requests.size();
        for (std::size_t i = 0; i < cpu_outputs.size(); ++i)
            outputs[cpu_output_indices[i]] = std::move(cpu_outputs[i]);
    }
    return outputs;
}

std::vector<std::vector<float>> QwenRuntime::matvec_token_batch(
    const std::vector<std::string>& names, std::span<const float> inputs,
    std::size_t token_count, std::size_t input_width) const {
    if (token_count == 0 || input_width == 0 || token_count > std::numeric_limits<std::size_t>::max() / input_width ||
        inputs.size() != token_count * input_width)
        throw std::invalid_argument("dimensoes invalidas para matvec de tokens em lote");

    constexpr std::size_t token_chunk = max_vulkan_prefill_token_batch;
    std::vector<std::vector<float>> outputs(names.size());
    for (std::size_t first = 0; first < token_count; first += token_chunk) {
        const auto count = std::min(token_chunk, token_count - first);
        const auto chunk_inputs = inputs.subspan(first * input_width, count * input_width);
        bool executed_on_gpu = false;
        if (vulkan_ && !names.empty() && names.size() <= 3) {
            std::vector<VulkanMatVecRequest> requests;
            requests.reserve(names.size());
            for (const auto& name : names) {
                const auto& item = tensor(name);
                requests.push_back({&item, model_.tensor_data(item)});
            }
            if (auto chunk_outputs = vulkan_->try_matvec_token_batch(requests, chunk_inputs, count, input_width)) {
                ++gpu_batch_submissions_;
                for (std::size_t projection = 0; projection < names.size(); ++projection) {
                    auto& output = outputs[projection];
                    output.insert(output.end(), (*chunk_outputs)[projection].begin(),
                                  (*chunk_outputs)[projection].end());
                }
                executed_on_gpu = true;
            }
        }
        if (!executed_on_gpu) {
            for (std::size_t token = 0; token < count; ++token) {
                const auto one_input = chunk_inputs.subspan(token * input_width, input_width);
                auto one_output = matvec_batch(names, one_input);
                for (std::size_t projection = 0; projection < names.size(); ++projection)
                    outputs[projection].insert(outputs[projection].end(), one_output[projection].begin(),
                                               one_output[projection].end());
            }
        }
    }
    return outputs;
}

std::vector<float> QwenRuntime::matvec_swiglu_down(
    const std::string& prefix, std::span<const float> input) const {
    const auto& gate = tensor(prefix + "ffn_gate.weight");
    const auto& up = tensor(prefix + "ffn_up.weight");
    const auto& down = tensor(prefix + "ffn_down.weight");
    if (vulkan_) {
        if (auto output = vulkan_->try_swiglu_down(
                gate, model_.tensor_data(gate), up, model_.tensor_data(up),
                down, model_.tensor_data(down), input)) {
            ++gpu_batch_submissions_;
            ++gpu_fused_mlp_submissions_;
            return std::move(*output);
        }
    }
    auto gate_up = matvec_batch({prefix + "ffn_gate.weight", prefix + "ffn_up.weight"}, input);
    auto gate_values = std::move(gate_up[0]);
    auto up_values = std::move(gate_up[1]);
    if (gate_values.size() != up_values.size()) throw std::runtime_error("gate e up com tamanhos diferentes");
    cpu_silu(gate_values);
    for (std::size_t i = 0; i < gate_values.size(); ++i) gate_values[i] *= up_values[i];
    return matvec(prefix + "ffn_down.weight", gate_values);
}

std::vector<float> QwenRuntime::forward_qwen35_recurrent(std::size_t layer,
                                                         std::span<const float> normalized) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    const auto key_dim = config_.linear_key_heads * config_.linear_head_dimension;
    const auto value_dim = config_.linear_value_heads * config_.linear_value_dimension;
    const auto conv_dim = key_dim * 2 + value_dim;
    std::vector<float> mixed, gate, alpha, beta;
    if (has_tensor(prefix + "attn_qkv_gate.weight")) {
        auto qkv_gate = matvec(prefix + "attn_qkv_gate.weight", normalized);
        if (qkv_gate.size() != conv_dim + value_dim)
            throw std::runtime_error("largura invalida no tensor attn_qkv_gate Qwen3.5");
        mixed.assign(qkv_gate.begin(), qkv_gate.begin() + static_cast<std::ptrdiff_t>(conv_dim));
        gate.assign(qkv_gate.begin() + static_cast<std::ptrdiff_t>(conv_dim), qkv_gate.end());
        auto beta_alpha = matvec(prefix + "ssm_beta_alpha.weight", normalized);
        if (beta_alpha.size() != config_.linear_value_heads * 2)
            throw std::runtime_error("largura invalida no tensor ssm_beta_alpha Qwen3.5");
        beta.assign(beta_alpha.begin(), beta_alpha.begin() + static_cast<std::ptrdiff_t>(config_.linear_value_heads));
        alpha.assign(beta_alpha.begin() + static_cast<std::ptrdiff_t>(config_.linear_value_heads), beta_alpha.end());
    } else {
        auto projections = matvec_batch({prefix + "attn_qkv.weight", prefix + "attn_gate.weight",
                                         prefix + "ssm_alpha.weight", prefix + "ssm_beta.weight"}, normalized);
        mixed = std::move(projections[0]);
        gate = std::move(projections[1]);
        alpha = std::move(projections[2]);
        beta = std::move(projections[3]);
    }
    auto& state = recurrent_states_.at(layer);
    const auto conv_weights = vector(prefix + "ssm_conv1d.weight");
    if (mixed.size() != conv_dim || gate.size() != value_dim || alpha.size() != config_.linear_value_heads ||
        beta.size() != config_.linear_value_heads || conv_weights.size() != conv_dim * config_.linear_conv_kernel)
        throw std::runtime_error("dimensoes invalidas nos tensores Gated DeltaNet da camada " + std::to_string(layer));

    std::vector<float> qkv(conv_dim);
    const auto history = config_.linear_conv_kernel - 1;
    for (std::size_t channel = 0; channel < conv_dim; ++channel) {
        float sum = mixed[channel] * conv_weights[channel * config_.linear_conv_kernel + history];
        for (std::size_t tap = 0; tap < history; ++tap)
            sum += state.convolution[channel * history + tap] * conv_weights[channel * config_.linear_conv_kernel + tap];
        qkv[channel] = sum / (1.0f + std::exp(-sum));
        for (std::size_t tap = 0; tap + 1 < history; ++tap)
            state.convolution[channel * history + tap] = state.convolution[channel * history + tap + 1];
        if (history) state.convolution[channel * history + history - 1] = mixed[channel];
    }

    std::vector<float> query(qkv.begin(), qkv.begin() + static_cast<std::ptrdiff_t>(key_dim));
    std::vector<float> key(qkv.begin() + static_cast<std::ptrdiff_t>(key_dim),
                           qkv.begin() + static_cast<std::ptrdiff_t>(2 * key_dim));
    std::vector<float> value(qkv.begin() + static_cast<std::ptrdiff_t>(2 * key_dim), qkv.end());
    const auto a_bias = vector(prefix + "ssm_dt.bias");
    const auto a_log = vector(prefix + "ssm_a");
    const auto norm_weights = vector(prefix + "ssm_norm.weight");
    if (a_bias.size() != config_.linear_value_heads || a_log.size() != config_.linear_value_heads ||
        norm_weights.size() != config_.linear_value_dimension)
        throw std::runtime_error("metadados/tensores de estado recorrente invalidos");

    std::vector<float> output(value_dim);
    const auto key_head_dimension = config_.linear_head_dimension;
    const auto value_head_dimension = config_.linear_value_dimension;
    for (std::size_t head = 0; head < config_.linear_value_heads; ++head) {
        // GGUF stores value heads in tiled order: value head j uses key head j % key_heads.
        auto* q = query.data() + (head % config_.linear_key_heads) * key_head_dimension;
        auto* k = key.data() + (head % config_.linear_key_heads) * key_head_dimension;
        float q2 = 1e-6f, k2 = 1e-6f;
        for (std::size_t i = 0; i < key_head_dimension; ++i) { q2 += q[i] * q[i]; k2 += k[i] * k[i]; }
        const float qscale = 1.0f / std::sqrt(q2 * static_cast<float>(key_head_dimension));
        const float kscale = 1.0f / std::sqrt(k2);
        // GGUF stores ssm_a as -exp(A_log), not as A_log itself.
        const float decay = std::exp(a_log[head] * softplus(alpha[head] + a_bias[head]));
        const float write = sigmoid(beta[head]);
        const auto state_base = head * key_head_dimension * value_head_dimension;
        for (std::size_t i = 0; i < key_head_dimension * value_head_dimension; ++i)
            state.delta_state[state_base + i] *= decay;
        float prediction[128]{};
        if (value_head_dimension > 128) throw std::runtime_error("dimensao de valor acima do limite validado");
        for (std::size_t ki = 0; ki < key_head_dimension; ++ki) {
            const float kval = k[ki] * kscale;
            for (std::size_t vi = 0; vi < value_head_dimension; ++vi)
                prediction[vi] += state.delta_state[state_base + ki * value_head_dimension + vi] * kval;
        }
        for (std::size_t vi = 0; vi < value_head_dimension; ++vi) {
            const float delta = (value[head * value_head_dimension + vi] - prediction[vi]) * write;
            for (std::size_t ki = 0; ki < key_head_dimension; ++ki)
                state.delta_state[state_base + ki * value_head_dimension + vi] += k[ki] * kscale * delta;
        }
        std::span<float> out_head(output.data() + head * value_head_dimension, value_head_dimension);
        for (std::size_t vi = 0; vi < value_head_dimension; ++vi) {
            float sum = 0.0f;
            for (std::size_t ki = 0; ki < key_head_dimension; ++ki)
                sum += state.delta_state[state_base + ki * value_head_dimension + vi] * q[ki] * qscale;
            out_head[vi] = sum;
        }
        qwen35_rms_norm(out_head, norm_weights, config_.rms_norm_epsilon, false);
        for (std::size_t i = 0; i < value_head_dimension; ++i) {
            const float z = gate[head * value_head_dimension + i];
            out_head[i] *= z / (1.0f + std::exp(-z));
        }
    }
    return matvec(prefix + "ssm_out.weight", output);
}

std::vector<float> QwenRuntime::forward_qwen35_attention(std::size_t layer, std::size_t position,
                                                          std::span<const float> normalized) {
    const auto prefix = "blk." + std::to_string(layer) + ".";
    auto q_and_gate = matvec(prefix + "attn_q.weight", normalized);
    const auto query_width = config_.query_heads * config_.head_dimension;
    if (q_and_gate.size() != query_width * 2) throw std::runtime_error("largura inesperada em Qwen3.5 Q/G");
    std::vector<float> query(query_width), gate(query_width);
    // The source projection packs [Q_head, gate_head] for each attention head.
    // Deinterleave by head before applying Q/K normalization and RoPE.
    for (std::size_t head = 0; head < config_.query_heads; ++head) {
        const auto source = head * config_.head_dimension * 2;
        const auto target = head * config_.head_dimension;
        std::copy_n(q_and_gate.begin() + static_cast<std::ptrdiff_t>(source), config_.head_dimension,
                    query.begin() + static_cast<std::ptrdiff_t>(target));
        std::copy_n(q_and_gate.begin() + static_cast<std::ptrdiff_t>(source + config_.head_dimension),
                    config_.head_dimension, gate.begin() + static_cast<std::ptrdiff_t>(target));
    }
    auto key = matvec(prefix + "attn_k.weight", normalized);
    auto value = matvec(prefix + "attn_v.weight", normalized);
    const auto qnorm = vector(prefix + "attn_q_norm.weight");
    const auto knorm = vector(prefix + "attn_k_norm.weight");
    for (std::size_t h = 0; h < config_.query_heads; ++h)
        qwen35_rms_norm(std::span<float>(query).subspan(h * config_.head_dimension, config_.head_dimension), qnorm,
                        config_.rms_norm_epsilon, false);
    for (std::size_t h = 0; h < config_.kv_heads; ++h)
        qwen35_rms_norm(std::span<float>(key).subspan(h * config_.head_dimension, config_.head_dimension), knorm,
                        config_.rms_norm_epsilon, false);
    qwen35_rope_partial(query, config_.query_heads, config_.head_dimension, config_.rotary_dimension_count,
                        position, config_.rope_frequency_base);
    qwen35_rope_partial(key, config_.kv_heads, config_.head_dimension, config_.rotary_dimension_count,
                        position, config_.rope_frequency_base);
    std::vector<float> attended(query.size());
    kv_cache_.append_and_attend(layer, position, query, key, value, attended);
    for (std::size_t i = 0; i < attended.size(); ++i) attended[i] *= sigmoid(gate[i]);
    return matvec(prefix + "attn_output.weight", attended);
}

std::vector<float> QwenRuntime::forward_token(std::uint32_t token_id, std::size_t position,
                                               bool calculate_logits) {
    if (position >= config_.context_length) throw std::out_of_range("posicao excede contexto configurado");
    if (capture_decode_layer_outputs_ && calculate_logits) decode_layer_outputs_.clear();
    auto hidden = cpu_embedding(tensor("token_embd.weight"),
                                model_.tensor_data(tensor("token_embd.weight")), token_id);
    for (std::size_t layer = 0; layer < config_.layer_count;) {
        if (config_.architecture != "qwen35" && vulkan_ && gpu_attention_preferred_ &&
            layer + 1 < config_.layer_count) {
            constexpr std::size_t max_decode_chain = 40;
            const auto chain_size = std::min(max_decode_chain, config_.layer_count - layer);
            std::array<VulkanDecodeLayerRequest, max_decode_chain> requests{};
            std::array<std::vector<float>, max_decode_chain> attention_norms;
            std::array<std::vector<float>, max_decode_chain> q_norms;
            std::array<std::vector<float>, max_decode_chain> k_norms;
            std::array<std::vector<float>, max_decode_chain> q_biases;
            std::array<std::vector<float>, max_decode_chain> k_biases;
            std::array<std::vector<float>, max_decode_chain> v_biases;
            std::array<std::vector<float>, max_decode_chain> ffn_norms;
            const auto first_residual = hidden;
            for (std::size_t slot = 0; slot < chain_size; ++slot) {
                const auto current_layer = layer + slot;
                const auto prefix = "blk." + std::to_string(current_layer) + ".";
                attention_norms[slot] = vector(prefix + "attn_norm.weight");
                ffn_norms[slot] = vector(prefix + "ffn_norm.weight");
                if (config_.architecture == "qwen3") {
                    q_norms[slot] = vector(prefix + "attn_q_norm.weight");
                    k_norms[slot] = vector(prefix + "attn_k_norm.weight");
                }
                if (has_tensor(prefix + "attn_q.bias")) q_biases[slot] = vector(prefix + "attn_q.bias");
                if (has_tensor(prefix + "attn_k.bias")) k_biases[slot] = vector(prefix + "attn_k.bias");
                if (has_tensor(prefix + "attn_v.bias")) v_biases[slot] = vector(prefix + "attn_v.bias");
                auto& request = requests[slot];
                request.layer = current_layer;
                request.attention_norm = attention_norms[slot];
                request.q_norm = q_norms[slot];
                request.k_norm = k_norms[slot];
                request.q_bias = q_biases[slot];
                request.k_bias = k_biases[slot];
                request.v_bias = v_biases[slot];
                request.ffn_norm = ffn_norms[slot];
                for (std::size_t projection = 0; projection < request.qkv_projections.size(); ++projection) {
                    const auto name = prefix + (projection == 0 ? "attn_q.weight" :
                                                projection == 1 ? "attn_k.weight" : "attn_v.weight");
                    const auto& item = tensor(name);
                    request.qkv_projections[projection] = {&item, model_.tensor_data(item)};
                }
                const auto& output_projection = tensor(prefix + "attn_output.weight");
                request.output_projection = &output_projection;
                request.output_weights = model_.tensor_data(output_projection);
                for (std::size_t projection = 0; projection < request.ffn_projections.size(); ++projection) {
                    const auto name = prefix + (projection == 0 ? "ffn_gate.weight" :
                                                projection == 1 ? "ffn_up.weight" : "ffn_down.weight");
                    const auto& item = tensor(name);
                    request.ffn_projections[projection] = {&item, model_.tensor_data(item)};
                }
            }
            const auto output_norm = calculate_logits ? vector("output_norm.weight") : std::vector<float>{};
            const auto head_name = has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
            const auto& head_tensor = tensor(head_name);
            const VulkanMatVecRequest logits_projection{&head_tensor, model_.tensor_data(head_tensor)};
            if (auto result = vulkan_->try_qwen_decode_chain(
                    position, gpu_attention_context_capacity_, config_.query_heads, config_.kv_heads,
                    config_.head_dimension, config_.rms_norm_epsilon, config_.rope_frequency_base,
                    first_residual, std::span<const VulkanDecodeLayerRequest>(requests).first(chain_size),
                    calculate_logits, output_norm, calculate_logits ? &logits_projection : nullptr,
                    capture_decode_layer_outputs_ && calculate_logits)) {
                for (std::size_t slot = 0; slot < chain_size; ++slot)
                    kv_cache_.append(layer + slot, position, result->keys[slot], result->values[slot]);
                ++gpu_batch_submissions_;
                gpu_fused_mlp_submissions_ += chain_size;
                gpu_attention_batches_ += chain_size;
                gpu_attention_tokens_ += chain_size;
                layer += chain_size;
                if (calculate_logits) {
                    if (capture_decode_layer_outputs_) decode_layer_outputs_ = std::move(result->layer_outputs);
                    return std::move(result->logits);
                }
                hidden = std::move(result->output);
                continue;
            }
        }
        const auto prefix = "blk." + std::to_string(layer) + ".";
        const auto residual = hidden;
        auto normalized = hidden;
        const auto attention_norm = vector(prefix + "attn_norm.weight");
        if (config_.architecture == "qwen35")
            qwen35_rms_norm(normalized, attention_norm, config_.rms_norm_epsilon, false);
        else cpu_rms_norm(normalized, attention_norm, config_.rms_norm_epsilon);

        if (config_.architecture == "qwen35") {
            const bool recurrent = has_tensor(prefix + "ssm_a");
            auto mixed_output = recurrent ? forward_qwen35_recurrent(layer, normalized)
                                          : forward_qwen35_attention(layer, position, normalized);
            if (mixed_output.size() != residual.size()) throw std::runtime_error("saida do mixer Qwen3.5 com largura inesperada");
            for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = residual[i] + mixed_output[i];

            const auto ffn_residual = hidden;
            normalized = hidden;
            const auto ffn_norm = vector(prefix + "post_attention_norm.weight");
            qwen35_rms_norm(normalized, ffn_norm, config_.rms_norm_epsilon, false);
            auto gate_up = matvec_batch({prefix + "ffn_gate.weight", prefix + "ffn_up.weight"}, normalized);
            auto gate = std::move(gate_up[0]);
            auto up = std::move(gate_up[1]);
            if (gate.size() != up.size()) throw std::runtime_error("gate e up com tamanhos diferentes");
            cpu_silu(gate);
            for (std::size_t i = 0; i < gate.size(); ++i) gate[i] *= up[i];
            auto down = matvec(prefix + "ffn_down.weight", gate);
            if (down.size() != ffn_residual.size()) throw std::runtime_error("saida MLP com largura inesperada");
            for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = ffn_residual[i] + down[i];
            if (capture_decode_layer_outputs_ && calculate_logits) decode_layer_outputs_.push_back(hidden);
            ++layer;
            continue;
        }

        const auto& output_projection = tensor(prefix + "attn_output.weight");
        std::optional<std::vector<float>> attention_output;
        if (vulkan_ && gpu_attention_preferred_) {
            const std::array<std::string, 3> projection_names{
                prefix + "attn_q.weight", prefix + "attn_k.weight", prefix + "attn_v.weight"};
            std::array<VulkanMatVecRequest, 3> requests{};
            for (std::size_t i = 0; i < requests.size(); ++i) {
                const auto& item = tensor(projection_names[i]);
                requests[i] = {&item, model_.tensor_data(item)};
            }
            const auto q_norm = config_.architecture == "qwen3" ? vector(prefix + "attn_q_norm.weight")
                                                                   : std::vector<float>{};
            const auto k_norm = config_.architecture == "qwen3" ? vector(prefix + "attn_k_norm.weight")
                                                                   : std::vector<float>{};
            const auto q_bias = has_tensor(prefix + "attn_q.bias") ? vector(prefix + "attn_q.bias")
                                                                    : std::vector<float>{};
            const auto k_bias = has_tensor(prefix + "attn_k.bias") ? vector(prefix + "attn_k.bias")
                                                                    : std::vector<float>{};
            const auto v_bias = has_tensor(prefix + "attn_v.bias") ? vector(prefix + "attn_v.bias")
                                                                    : std::vector<float>{};
            const auto ffn_norm = vector(prefix + "ffn_norm.weight");
            const std::array<std::string, 3> ffn_names{
                prefix + "ffn_gate.weight", prefix + "ffn_up.weight", prefix + "ffn_down.weight"};
            std::array<VulkanMatVecRequest, 3> ffn_projections{};
            for (std::size_t i = 0; i < ffn_projections.size(); ++i) {
                const auto& item = tensor(ffn_names[i]);
                ffn_projections[i] = {&item, model_.tensor_data(item)};
            }
            const VulkanFfnRequest ffn{residual, ffn_norm, ffn_projections};
            auto fused = vulkan_->try_qkv_attention_output(
                layer, position, gpu_attention_context_capacity_, 1, config_.query_heads, config_.kv_heads,
                config_.head_dimension, config_.rms_norm_epsilon, config_.rope_frequency_base,
                requests, normalized, q_norm, k_norm, q_bias, k_bias, v_bias,
                output_projection, model_.tensor_data(output_projection), &ffn);
            if (fused) {
                kv_cache_.append(layer, position, fused->key, fused->value);
                hidden = std::move(fused->output);
                ++gpu_batch_submissions_;
                ++gpu_attention_batches_;
                ++gpu_attention_tokens_;
                ++gpu_fused_mlp_submissions_;
                if (capture_decode_layer_outputs_ && calculate_logits) decode_layer_outputs_.push_back(hidden);
                ++layer;
                continue;
            }
        }
        if (!attention_output) {
            auto qkv = matvec_batch({prefix + "attn_q.weight", prefix + "attn_k.weight",
                                     prefix + "attn_v.weight"}, normalized);
            auto query = std::move(qkv[0]);
            auto key = std::move(qkv[1]);
            auto value = std::move(qkv[2]);
            for (auto* projection : {&query, &key, &value}) {
                const auto suffix = projection == &query ? "attn_q.bias" :
                                    projection == &key ? "attn_k.bias" : "attn_v.bias";
                const auto bias_name = prefix + suffix;
                if (has_tensor(bias_name)) {
                    const auto bias = vector(bias_name);
                    if (bias.size() != projection->size())
                        throw std::runtime_error("bias/projecao com tamanhos diferentes: " + bias_name);
                    for (std::size_t i = 0; i < bias.size(); ++i) (*projection)[i] += bias[i];
                }
            }
            if (config_.architecture == "qwen3") {
                const auto q_norm = vector(prefix + "attn_q_norm.weight");
                const auto k_norm = vector(prefix + "attn_k_norm.weight");
                for (std::size_t head = 0; head < config_.query_heads; ++head)
                    cpu_rms_norm(std::span<float>(query).subspan(head * config_.head_dimension,
                                    config_.head_dimension), q_norm, config_.rms_norm_epsilon);
                for (std::size_t head = 0; head < config_.kv_heads; ++head)
                    cpu_rms_norm(std::span<float>(key).subspan(head * config_.head_dimension,
                                    config_.head_dimension), k_norm, config_.rms_norm_epsilon);
            }
            cpu_rope(query, config_.query_heads, config_.head_dimension, position, config_.rope_frequency_base);
            cpu_rope(key, config_.kv_heads, config_.head_dimension, position, config_.rope_frequency_base);
            kv_cache_.append(layer, position, key, value);
            if (vulkan_ && gpu_attention_preferred_) {
                attention_output = vulkan_->try_attention_output_batch(
                    layer, position, gpu_attention_context_capacity_, 1, config_.query_heads, config_.kv_heads,
                    config_.head_dimension, query, key, value, output_projection,
                    model_.tensor_data(output_projection));
            }
            if (attention_output) {
                ++gpu_batch_submissions_;
                ++gpu_attention_batches_;
                ++gpu_attention_tokens_;
            } else {
                ++cpu_attention_tokens_;
                std::vector<float> attended(query.size());
                kv_cache_.attend(layer, position, query, attended);
                attention_output = matvec(prefix + "attn_output.weight", attended);
            }
        }
        if (attention_output->size() != residual.size()) throw std::runtime_error("saida de atencao com largura inesperada");
        for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = residual[i] + (*attention_output)[i];

        const auto ffn_residual = hidden;
        normalized = hidden;
        const auto ffn_norm = vector(prefix + "ffn_norm.weight");
        cpu_rms_norm(normalized, ffn_norm, config_.rms_norm_epsilon);
        auto down = matvec_swiglu_down(prefix, normalized);
        if (down.size() != ffn_residual.size()) throw std::runtime_error("saida MLP com largura inesperada");
        for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = ffn_residual[i] + down[i];
        if (capture_decode_layer_outputs_ && calculate_logits) decode_layer_outputs_.push_back(hidden);
        ++layer;
    }

    if (!calculate_logits) return {};
    const auto output_norm = vector("output_norm.weight");
    if (config_.architecture == "qwen35") qwen35_rms_norm(hidden, output_norm, config_.rms_norm_epsilon, false);
    else cpu_rms_norm(hidden, output_norm, config_.rms_norm_epsilon);
    const auto head = has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    return matvec(head, hidden);
}

std::vector<float> QwenRuntime::forward_prompt_tokens(std::span<const std::uint32_t> token_ids) {
    if (token_ids.empty()) throw std::invalid_argument("prompt nao gerou tokens");
    if (token_ids.size() > config_.context_length)
        throw std::out_of_range("prompt excede contexto configurado");
    if (config_.architecture == "qwen35") {
        std::vector<float> logits;
        for (std::size_t position = 0; position < token_ids.size(); ++position)
            logits = forward_token(token_ids[position], position, position + 1 == token_ids.size());
        return logits;
    }

    const auto token_count = token_ids.size();
    const auto hidden_width = config_.hidden_size;
    std::vector<float> hidden(token_count * hidden_width);
    const auto& embedding = tensor("token_embd.weight");
    const auto embedding_data = model_.tensor_data(embedding);
    for (std::size_t token = 0; token < token_count; ++token) {
        const auto values = cpu_embedding(embedding, embedding_data, token_ids[token]);
        std::copy(values.begin(), values.end(), hidden.begin() + static_cast<std::ptrdiff_t>(token * hidden_width));
    }

    const auto query_width = config_.query_heads * config_.head_dimension;
    const auto kv_width = config_.kv_heads * config_.head_dimension;
    for (std::size_t layer = 0; layer < config_.layer_count; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        const auto residual = hidden;
        auto normalized = hidden;
        const auto attention_norm = vector(prefix + "attn_norm.weight");
        for (std::size_t token = 0; token < token_count; ++token)
            cpu_rms_norm(std::span<float>(normalized).subspan(token * hidden_width, hidden_width),
                         attention_norm, config_.rms_norm_epsilon);

        std::vector<float> fused_prefix_output;
        std::size_t fused_prefix_tokens = 0;
        if (vulkan_ && gpu_attention_preferred_) {
            const std::array<std::string, 3> qkv_names{
                prefix + "attn_q.weight", prefix + "attn_k.weight", prefix + "attn_v.weight"};
            std::array<VulkanMatVecRequest, 3> qkv_requests{};
            for (std::size_t index = 0; index < qkv_requests.size(); ++index) {
                const auto& item = tensor(qkv_names[index]);
                qkv_requests[index] = {&item, model_.tensor_data(item)};
            }
            const auto q_norm = config_.architecture == "qwen3" ? vector(prefix + "attn_q_norm.weight")
                                                                   : std::vector<float>{};
            const auto k_norm = config_.architecture == "qwen3" ? vector(prefix + "attn_k_norm.weight")
                                                                   : std::vector<float>{};
            const auto q_bias = has_tensor(prefix + "attn_q.bias") ? vector(prefix + "attn_q.bias")
                                                                    : std::vector<float>{};
            const auto k_bias = has_tensor(prefix + "attn_k.bias") ? vector(prefix + "attn_k.bias")
                                                                    : std::vector<float>{};
            const auto v_bias = has_tensor(prefix + "attn_v.bias") ? vector(prefix + "attn_v.bias")
                                                                    : std::vector<float>{};
            const auto ffn_norm = vector(prefix + "ffn_norm.weight");
            const std::array<std::string, 3> ffn_names{
                prefix + "ffn_gate.weight", prefix + "ffn_up.weight", prefix + "ffn_down.weight"};
            std::array<VulkanMatVecRequest, 3> ffn_projections{};
            for (std::size_t index = 0; index < ffn_projections.size(); ++index) {
                const auto& item = tensor(ffn_names[index]);
                ffn_projections[index] = {&item, model_.tensor_data(item)};
            }
            const auto& output_projection = tensor(prefix + "attn_output.weight");
            constexpr std::size_t fused_prefill_chunk = max_vulkan_prefill_token_batch;
            for (std::size_t first = 0; first < token_count; first += fused_prefill_chunk) {
                const auto count = std::min(fused_prefill_chunk, token_count - first);
                const auto residual_chunk = std::span<const float>(residual).subspan(
                    first * hidden_width, count * hidden_width);
                const VulkanFfnRequest ffn_request{
                    residual_chunk, ffn_norm, ffn_projections, config_.rms_norm_epsilon};
                auto fused = vulkan_->try_qkv_attention_output(
                    layer, first, gpu_attention_context_capacity_, count,
                    config_.query_heads, config_.kv_heads, config_.head_dimension,
                    config_.rms_norm_epsilon, config_.rope_frequency_base, qkv_requests,
                    std::span<const float>(normalized).subspan(first * hidden_width, count * hidden_width),
                    q_norm, k_norm, q_bias, k_bias, v_bias, output_projection,
                    model_.tensor_data(output_projection), &ffn_request);
                if (!fused) break;
                if (fused_prefix_tokens == 0) fused_prefix_output.resize(token_count * hidden_width);
                const auto expected_hidden = count * hidden_width;
                const auto expected_kv = count * kv_width;
                if (fused->output.size() != expected_hidden || fused->key.size() != expected_kv ||
                    fused->value.size() != expected_kv)
                    throw std::runtime_error("saida QKV/MLP fundida com largura inesperada no prefill");
                std::copy(fused->output.begin(), fused->output.end(),
                          fused_prefix_output.begin() + static_cast<std::ptrdiff_t>(first * hidden_width));
                for (std::size_t token = 0; token < count; ++token) {
                    kv_cache_.append(layer, first + token,
                        std::span<const float>(fused->key).subspan(token * kv_width, kv_width),
                        std::span<const float>(fused->value).subspan(token * kv_width, kv_width));
                }
                fused_prefix_tokens += count;
                ++gpu_batch_submissions_;
                ++gpu_fused_mlp_submissions_;
                ++gpu_attention_batches_;
                gpu_attention_tokens_ += count;
            }
            if (fused_prefix_tokens == token_count) {
                hidden = std::move(fused_prefix_output);
                continue;
            }
        }

        const auto tail_offset = fused_prefix_tokens * hidden_width;
        const auto tail_token_count = token_count - fused_prefix_tokens;
        const auto tail_hidden_count = tail_token_count * hidden_width;
        const auto tail_residual = std::span<const float>(residual).subspan(tail_offset, tail_hidden_count);
        const auto tail_normalized = std::span<const float>(normalized).subspan(tail_offset, tail_hidden_count);
        if (fused_prefix_tokens != 0)
            std::copy_n(fused_prefix_output.begin(), tail_offset, hidden.begin());

        auto qkv = matvec_token_batch({prefix + "attn_q.weight", prefix + "attn_k.weight",
                                       prefix + "attn_v.weight"}, tail_normalized, tail_token_count, hidden_width);
        if (qkv[0].size() != tail_token_count * query_width || qkv[1].size() != tail_token_count * kv_width ||
            qkv[2].size() != tail_token_count * kv_width)
            throw std::runtime_error("largura Q/K/V inesperada no prefill em lote");
        auto& query = qkv[0];
        auto& key = qkv[1];
        auto& value = qkv[2];
        for (auto* projection : {&query, &key, &value}) {
            const auto suffix = projection == &query ? "attn_q.bias" : projection == &key ? "attn_k.bias" : "attn_v.bias";
            const auto bias_name = prefix + suffix;
            if (!has_tensor(bias_name)) continue;
            const auto bias = vector(bias_name);
            const auto width = projection->size() / tail_token_count;
            if (bias.size() != width) throw std::runtime_error("bias/projecao com tamanhos diferentes: " + bias_name);
            for (std::size_t token = 0; token < tail_token_count; ++token)
                for (std::size_t i = 0; i < width; ++i)
                    (*projection)[token * width + i] += bias[i];
        }

        const auto q_norm = config_.architecture == "qwen3" ? vector(prefix + "attn_q_norm.weight")
                                                               : std::vector<float>{};
        const auto k_norm = config_.architecture == "qwen3" ? vector(prefix + "attn_k_norm.weight")
                                                               : std::vector<float>{};
        for (std::size_t token = 0; token < tail_token_count; ++token) {
            const auto position = fused_prefix_tokens + token;
            auto q = std::span<float>(query).subspan(token * query_width, query_width);
            auto k = std::span<float>(key).subspan(token * kv_width, kv_width);
            const auto v = std::span<const float>(value).subspan(token * kv_width, kv_width);
            if (config_.architecture == "qwen3") {
                for (std::size_t head = 0; head < config_.query_heads; ++head)
                    cpu_rms_norm(q.subspan(head * config_.head_dimension, config_.head_dimension),
                                 q_norm, config_.rms_norm_epsilon);
                for (std::size_t head = 0; head < config_.kv_heads; ++head)
                    cpu_rms_norm(k.subspan(head * config_.head_dimension, config_.head_dimension),
                                 k_norm, config_.rms_norm_epsilon);
            }
            cpu_rope(q, config_.query_heads, config_.head_dimension, position, config_.rope_frequency_base);
            cpu_rope(k, config_.kv_heads, config_.head_dimension, position, config_.rope_frequency_base);
            kv_cache_.append(layer, position, k, v);
        }

        std::vector<float> attention_output_values;
        bool fused_attention = vulkan_ != nullptr && gpu_attention_preferred_;
        bool fused_attention_mlp = false;
        if (fused_attention) {
            const auto ffn_norm = vector(prefix + "ffn_norm.weight");
            const std::array<VulkanMatVecRequest, 3> ffn_projections{{
                {&tensor(prefix + "ffn_gate.weight"), model_.tensor_data(tensor(prefix + "ffn_gate.weight"))},
                {&tensor(prefix + "ffn_up.weight"), model_.tensor_data(tensor(prefix + "ffn_up.weight"))},
                {&tensor(prefix + "ffn_down.weight"), model_.tensor_data(tensor(prefix + "ffn_down.weight"))}}};
            const auto& output_projection = tensor(prefix + "attn_output.weight");
            attention_output_values.reserve(tail_hidden_count);
            constexpr std::size_t attention_chunk = max_vulkan_prefill_token_batch;
            for (std::size_t first = 0; first < tail_token_count; first += attention_chunk) {
                const auto count = std::min(attention_chunk, tail_token_count - first);
                const auto chunk_residual = tail_residual.subspan(
                    first * hidden_width, count * hidden_width);
                const VulkanFfnRequest ffn_request{
                    chunk_residual, ffn_norm, ffn_projections, config_.rms_norm_epsilon};
                const auto q = std::span<const float>(query).subspan(first * query_width, count * query_width);
                const auto k = std::span<const float>(key).subspan(first * kv_width, count * kv_width);
                const auto v = std::span<const float>(value).subspan(first * kv_width, count * kv_width);
                auto output = vulkan_->try_attention_output_batch(
                    layer, fused_prefix_tokens + first, gpu_attention_context_capacity_, count,
                    config_.query_heads, config_.kv_heads, config_.head_dimension,
                    q, k, v, output_projection, model_.tensor_data(output_projection), &ffn_request);
                if (!output) {
                    fused_attention = false;
                    attention_output_values.clear();
                    break;
                }
                ++gpu_batch_submissions_;
                ++gpu_fused_mlp_submissions_;
                ++gpu_attention_batches_;
                gpu_attention_tokens_ += count;
                attention_output_values.insert(attention_output_values.end(), output->begin(), output->end());
            }
            fused_attention_mlp = fused_attention;
        }
        if (fused_attention && !fused_attention_mlp) {
            const auto& output_projection = tensor(prefix + "attn_output.weight");
            attention_output_values.reserve(tail_hidden_count);
            constexpr std::size_t attention_chunk = max_vulkan_prefill_token_batch;
            for (std::size_t first = 0; first < tail_token_count; first += attention_chunk) {
                const auto count = std::min(attention_chunk, tail_token_count - first);
                const auto q = std::span<const float>(query).subspan(first * query_width, count * query_width);
                const auto k = std::span<const float>(key).subspan(first * kv_width, count * kv_width);
                const auto v = std::span<const float>(value).subspan(first * kv_width, count * kv_width);
                auto output = vulkan_->try_attention_output_batch(
                    layer, fused_prefix_tokens + first, gpu_attention_context_capacity_, count,
                    config_.query_heads, config_.kv_heads,
                    config_.head_dimension, q, k, v, output_projection, model_.tensor_data(output_projection));
                if (!output) { fused_attention = false; break; }
                ++gpu_batch_submissions_;
                ++gpu_attention_batches_;
                gpu_attention_tokens_ += count;
                attention_output_values.insert(attention_output_values.end(), output->begin(), output->end());
            }
        }
        if (!fused_attention) {
            cpu_attention_tokens_ += tail_token_count;
            std::vector<float> attended(tail_token_count * query_width);
            for (std::size_t token = 0; token < tail_token_count; ++token)
                kv_cache_.attend(layer, fused_prefix_tokens + token,
                                 std::span<const float>(query).subspan(token * query_width, query_width),
                                 std::span<float>(attended).subspan(token * query_width, query_width));
            auto attention_outputs = matvec_token_batch({prefix + "attn_output.weight"}, attended,
                                                         tail_token_count, query_width);
            attention_output_values = std::move(attention_outputs[0]);
        }
        if (fused_attention_mlp) {
            if (attention_output_values.size() != tail_hidden_count)
                throw std::runtime_error("largura do bloco Vulkan atencao+MLP inesperada no prefill");
            std::copy(attention_output_values.begin(), attention_output_values.end(),
                      hidden.begin() + static_cast<std::ptrdiff_t>(tail_offset));
            continue;
        }
        if (attention_output_values.size() != tail_hidden_count)
            throw std::runtime_error("largura da projecao de atencao inesperada no prefill em lote");
        std::copy(attention_output_values.begin(), attention_output_values.end(),
                  hidden.begin() + static_cast<std::ptrdiff_t>(tail_offset));
        for (std::size_t i = 0; i < tail_hidden_count; ++i) hidden[tail_offset + i] += tail_residual[i];

        const std::vector<float> ffn_residual(
            hidden.begin() + static_cast<std::ptrdiff_t>(tail_offset), hidden.end());
        auto ffn_normalized = ffn_residual;
        const auto ffn_norm = vector(prefix + "ffn_norm.weight");
        for (std::size_t token = 0; token < tail_token_count; ++token)
            cpu_rms_norm(std::span<float>(ffn_normalized).subspan(token * hidden_width, hidden_width),
                         ffn_norm, config_.rms_norm_epsilon);
        std::vector<float> down_values;
        if (vulkan_) {
            const auto& gate = tensor(prefix + "ffn_gate.weight");
            const auto& up = tensor(prefix + "ffn_up.weight");
            const auto& down = tensor(prefix + "ffn_down.weight");
            if (auto fused = vulkan_->try_swiglu_down(
                    gate, model_.tensor_data(gate), up, model_.tensor_data(up),
                    down, model_.tensor_data(down), ffn_normalized, tail_token_count)) {
                ++gpu_batch_submissions_;
                ++gpu_fused_mlp_submissions_;
                down_values = std::move(*fused);
            }
        }
        if (down_values.empty()) {
            auto gate_up = matvec_token_batch({prefix + "ffn_gate.weight", prefix + "ffn_up.weight"},
                                              ffn_normalized, tail_token_count, hidden_width);
            if (gate_up[0].size() != gate_up[1].size())
                throw std::runtime_error("larguras gate/up diferentes no prefill em lote");
            const auto intermediate_width = gate_up[0].size() / tail_token_count;
            for (std::size_t token = 0; token < tail_token_count; ++token) {
                auto gate = std::span<float>(gate_up[0]).subspan(token * intermediate_width, intermediate_width);
                const auto up = std::span<const float>(gate_up[1]).subspan(token * intermediate_width, intermediate_width);
                cpu_silu(gate);
                for (std::size_t i = 0; i < intermediate_width; ++i) gate[i] *= up[i];
            }
            auto down = matvec_token_batch({prefix + "ffn_down.weight"}, gate_up[0],
                                           tail_token_count, intermediate_width);
            down_values = std::move(down[0]);
        }
        if (down_values.size() != tail_hidden_count)
            throw std::runtime_error("largura da projecao down inesperada no prefill em lote");
        for (std::size_t i = 0; i < tail_hidden_count; ++i)
            hidden[tail_offset + i] = ffn_residual[i] + down_values[i];
    }

    auto final_hidden = std::span<float>(hidden).subspan((token_count - 1) * hidden_width, hidden_width);
    const auto output_norm = vector("output_norm.weight");
    cpu_rms_norm(final_hidden, output_norm, config_.rms_norm_epsilon);
    const auto head = has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    return matvec(head, final_hidden);
}

std::vector<float> QwenRuntime::evaluate_prompt(const std::vector<ChatMessage>& messages) {
    reset();
    const auto prompt_ids = tokenizer_.encode(format_chat_prompt(messages, model_.info()));
    if (prompt_ids.empty()) throw std::invalid_argument("prompt nao gerou tokens");
    if (prompt_ids.size() > config_.context_length)
        throw std::out_of_range("prompt excede contexto configurado");
    gpu_attention_context_capacity_ = prompt_ids.size();
    gpu_attention_preferred_ = prompt_ids.size() >= 64;
    return forward_prompt_tokens(prompt_ids);
}

std::vector<float> QwenRuntime::evaluate_raw_prompt(std::string_view prompt,
                                                   std::span<const std::uint32_t> suffix_token_ids) {
    reset();
    auto prompt_ids = tokenizer_.encode(prompt);
    prompt_ids.insert(prompt_ids.end(), suffix_token_ids.begin(), suffix_token_ids.end());
    if (prompt_ids.empty()) throw std::invalid_argument("prompt nao gerou tokens");
    if (prompt_ids.size() > config_.context_length)
        throw std::out_of_range("prompt excede contexto configurado");
    gpu_attention_context_capacity_ = prompt_ids.size();
    gpu_attention_preferred_ = prompt_ids.size() >= 64;
    return forward_prompt_tokens(prompt_ids);
}

IncrementalDecodeDiagnostics QwenRuntime::evaluate_incremental_raw_prompt(
    std::string_view prompt, std::span<const std::uint32_t> suffix_token_ids) {
    if (suffix_token_ids.empty())
        throw std::invalid_argument("diagnostico incremental exige ao menos um token de sufixo");
    reset();
    decode_layer_outputs_.clear();
    auto prompt_ids = tokenizer_.encode(prompt);
    if (prompt_ids.empty()) throw std::invalid_argument("prompt nao gerou tokens");
    if (prompt_ids.size() > config_.context_length ||
        suffix_token_ids.size() > config_.context_length - prompt_ids.size())
        throw std::out_of_range("prompt e sufixo excedem contexto configurado");
    gpu_attention_context_capacity_ = prompt_ids.size() + suffix_token_ids.size();
    gpu_attention_preferred_ = gpu_attention_context_capacity_ >= 64;

    capture_decode_layer_outputs_ = true;
    try {
        auto logits = forward_prompt_tokens(prompt_ids);
        for (std::size_t index = 0; index < suffix_token_ids.size(); ++index)
            logits = forward_token(suffix_token_ids[index], prompt_ids.size() + index,
                                   index + 1 == suffix_token_ids.size());
        capture_decode_layer_outputs_ = false;
        return {std::move(logits), std::move(decode_layer_outputs_)};
    } catch (...) {
        capture_decode_layer_outputs_ = false;
        decode_layer_outputs_.clear();
        throw;
    }
}

std::vector<ProjectionComparison> QwenRuntime::diagnose_first_layer_qkv(std::uint32_t token_id) const {
    if (config_.architecture == "qwen35")
        throw std::invalid_argument("diagnostico QKV da camada 0 nao se aplica ao Qwen3.5");
    if (!vulkan_) throw std::runtime_error("diagnostico QKV exige Vulkan ativo");

    auto normalized = cpu_embedding(tensor("token_embd.weight"),
                                    model_.tensor_data(tensor("token_embd.weight")), token_id);
    const auto attention_norm = vector("blk.0.attn_norm.weight");
    cpu_rms_norm(normalized, attention_norm, config_.rms_norm_epsilon);

    const std::array<std::string, 3> names{
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"};
    std::array<CpuMatVecRequest, 3> cpu_requests{};
    std::array<VulkanMatVecRequest, 3> gpu_requests{};
    for (std::size_t index = 0; index < names.size(); ++index) {
        const auto& item = tensor(names[index]);
        const auto weights = model_.tensor_data(item);
        cpu_requests[index] = {&item, weights};
        gpu_requests[index] = {&item, weights};
    }
    const auto cpu_values = cpu_matvec_batch(cpu_requests, normalized);
    const auto gpu_values = vulkan_->try_matvec_batch(gpu_requests, normalized);
    if (!gpu_values || gpu_values->size() != cpu_values.size())
        throw std::runtime_error("Vulkan nao conseguiu executar GEMV Q/K/V da camada 0");

    std::vector<ProjectionComparison> comparisons;
    comparisons.reserve(names.size());
    for (std::size_t index = 0; index < names.size(); ++index) {
        if ((*gpu_values)[index].size() != cpu_values[index].size())
            throw std::runtime_error("GPU/CPU retornaram larguras diferentes na projecao " + names[index]);
        double sum_squared_error = 0.0;
        double max_absolute_error = 0.0;
        for (std::size_t value = 0; value < cpu_values[index].size(); ++value) {
            const double error = std::abs(static_cast<double>((*gpu_values)[index][value]) -
                                          cpu_values[index][value]);
            max_absolute_error = std::max(max_absolute_error, error);
            sum_squared_error += error * error;
        }
        comparisons.push_back({names[index], cpu_values[index].size(), max_absolute_error,
                               std::sqrt(sum_squared_error / cpu_values[index].size())});
    }
    return comparisons;
}

GenerationResult QwenRuntime::generate(const std::vector<ChatMessage>& messages,
                                       const GenerationOptions& options,
                                       const std::function<void(std::string_view)>& on_token) {
    detail::validate_generation_options(options);
    gpu_batch_submissions_ = 0;
    gpu_fused_mlp_submissions_ = 0;
    gpu_single_matvec_calls_ = 0;
    cpu_matvec_fallbacks_ = 0;
    gpu_attention_batches_ = 0;
    cpu_attention_tokens_ = 0;
    gpu_attention_tokens_ = 0;
    if (vulkan_) vulkan_->reset_submission_counters();
    reset();
    const auto prompt_ids = tokenizer_.encode(format_chat_prompt(messages, model_.info()));
    if (prompt_ids.empty()) throw std::invalid_argument("prompt nao gerou tokens");
    if (prompt_ids.size() > config_.context_length ||
        options.max_tokens > config_.context_length - prompt_ids.size())
        throw std::out_of_range("prompt e resposta excedem contexto configurado");
    // The CPU attention path is faster for short interactive contexts. Choose
    // one path for the whole sequence so the device KV mirror never goes stale.
    constexpr std::size_t gpu_attention_min_sequence = 64;
    gpu_attention_context_capacity_ = prompt_ids.size() + options.max_tokens;
    gpu_attention_preferred_ = gpu_attention_context_capacity_ >= gpu_attention_min_sequence;

    std::mt19937_64 random(options.seed);
    const auto prefill_start = std::chrono::steady_clock::now();
    auto logits = forward_prompt_tokens(prompt_ids);
    const auto decode_start = std::chrono::steady_clock::now();
    const auto prefill_submissions = vulkan_ ? vulkan_->queue_submission_count() : 0;
    const auto prefill_fence_waits = vulkan_ ? vulkan_->fence_wait_count() : 0;

    GenerationResult result;
    result.prompt_tokens = prompt_ids.size();
    result.prefill_seconds = std::chrono::duration<double>(decode_start - prefill_start).count();
    result.token_ids.reserve(options.max_tokens);
    std::string pending_utf8;
    std::size_t decode_forward_tokens = 0;
    for (std::size_t generated = 0; generated < options.max_tokens; ++generated) {
        const auto next = detail::choose_token(logits, options, random);
        if (next == tokenizer_.eos_token_id()) {
            result.finish_reason = "stop";
            break;
        }
        result.token_ids.push_back(next);
        const auto piece = tokenizer_.decode({next});
        result.text += piece;
        if (on_token) {
            pending_utf8 += piece;
            std::size_t consumed = 0;
            const auto safe = sanitize_utf8_prefix(pending_utf8, false, consumed);
            if (!safe.empty()) on_token(safe);
            pending_utf8.erase(0, consumed);
        }
        if (generated + 1 < options.max_tokens) {
            logits = forward_token(next, prompt_ids.size() + generated);
            ++decode_forward_tokens;
        }
    }
    std::size_t consumed = 0;
    if (on_token && !pending_utf8.empty()) {
        const auto final_piece = sanitize_utf8_prefix(pending_utf8, true, consumed);
        if (!final_piece.empty()) on_token(final_piece);
    }
    std::size_t all_consumed = 0;
    result.text = sanitize_utf8_prefix(result.text, true, all_consumed);
    result.decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - decode_start).count();
    result.gpu_batch_submissions = gpu_batch_submissions_;
    result.gpu_fused_mlp_submissions = gpu_fused_mlp_submissions_;
    result.gpu_single_matvec_calls = gpu_single_matvec_calls_;
    result.cpu_matvec_fallbacks = cpu_matvec_fallbacks_;
    result.gpu_attention_batches = gpu_attention_batches_;
    result.cpu_attention_tokens = cpu_attention_tokens_;
    result.gpu_attention_tokens = gpu_attention_tokens_;
    result.decode_forward_tokens = decode_forward_tokens;
    if (vulkan_) {
        result.vulkan_queue_submissions = vulkan_->queue_submission_count();
        result.vulkan_fence_waits = vulkan_->fence_wait_count();
        result.vulkan_weight_upload_submissions = vulkan_->weight_upload_submission_count();
        result.prefill_vulkan_queue_submissions = prefill_submissions;
        result.prefill_vulkan_fence_waits = prefill_fence_waits;
        result.decode_vulkan_queue_submissions = result.vulkan_queue_submissions - prefill_submissions;
        result.decode_vulkan_fence_waits = result.vulkan_fence_waits - prefill_fence_waits;
    }
    return result;
}

void QwenRuntime::reset() {
    kv_cache_.clear();
    if (vulkan_) vulkan_->reset_kv_cache();
    decode_layer_outputs_.clear();
    for (auto& state : recurrent_states_) {
        std::fill(state.convolution.begin(), state.convolution.end(), 0.0f);
        std::fill(state.delta_state.begin(), state.delta_state.end(), 0.0f);
    }
}

} // namespace ynix_ai_engine
