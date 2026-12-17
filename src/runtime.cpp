#include "ynix_ai_engine/runtime.hpp"
#include "ynix_ai_engine/cpu.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ynix_ai_engine {
namespace {

std::uint64_t read_integer(const GgufInfo& info, const std::string& key, std::uint64_t fallback = 0) {
    const auto* value = info.find_metadata(key);
    if (const auto* integer = value ? std::get_if<std::uint64_t>(value) : nullptr) return *integer;
    return fallback;
}

float read_float(const GgufInfo& info, const std::string& key, float fallback) {
    const auto* value = info.find_metadata(key);
    if (const auto* number = value ? std::get_if<double>(value) : nullptr) return static_cast<float>(*number);
    if (const auto* integer = value ? std::get_if<std::uint64_t>(value) : nullptr) return static_cast<float>(*integer);
    return fallback;
}

std::string read_string(const GgufInfo& info, const std::string& key) {
    const auto* value = info.find_metadata(key);
    if (const auto* string = value ? std::get_if<std::string>(value) : nullptr) return *string;
    return {};
}

QwenConfig read_config(const GgufInfo& info, std::size_t context_length) {
    QwenConfig config;
    config.architecture = read_string(info, "general.architecture");
    if (config.architecture != "qwen2" && config.architecture != "qwen3")
        throw std::runtime_error("arquitetura nao suportada: " + config.architecture);
    const auto prefix = config.architecture + ".";
    config.hidden_size = static_cast<std::size_t>(read_integer(info, prefix + "embedding_length"));
    config.layer_count = static_cast<std::size_t>(read_integer(info, prefix + "block_count"));
    config.query_heads = static_cast<std::size_t>(read_integer(info, prefix + "attention.head_count"));
    config.kv_heads = static_cast<std::size_t>(read_integer(info, prefix + "attention.head_count_kv", config.query_heads));
    config.rope_frequency_base = read_float(info, prefix + "rope.freq_base", 1000000.0f);
    config.rms_norm_epsilon = read_float(info, prefix + "attention.layer_norm_rms_epsilon", 1e-6f);
    config.context_length = std::min(context_length, static_cast<std::size_t>(read_integer(info, prefix + "context_length", context_length)));
    if (config.hidden_size == 0 || config.layer_count == 0 || config.query_heads == 0 || config.kv_heads == 0)
        throw std::runtime_error("metadados GGUF incompletos para " + config.architecture);
    return config;
}

std::size_t read_head_dimension(const GgufInfo& info, const QwenConfig& config) {
    const auto q = std::find_if(info.tensors.begin(), info.tensors.end(),
        [](const TensorInfo& item) { return item.name == "blk.0.attn_q.weight"; });
    const auto k = std::find_if(info.tensors.begin(), info.tensors.end(),
        [](const TensorInfo& item) { return item.name == "blk.0.attn_k.weight"; });
    if (q == info.tensors.end() || k == info.tensors.end() || q->dimensions.size() < 2 || k->dimensions.size() < 2)
        throw std::runtime_error("projecoes Q/K ausentes ou invalidas no primeiro bloco");
    const auto q_width = static_cast<std::size_t>(q->dimensions[1]);
    const auto k_width = static_cast<std::size_t>(k->dimensions[1]);
    if (q_width % config.query_heads != 0 || k_width % config.kv_heads != 0 ||
        q_width / config.query_heads != k_width / config.kv_heads)
        throw std::runtime_error("dimensoes de Q/K nao correspondem as cabecas declaradas");
    return q_width / config.query_heads;
}

} // namespace

QwenRuntime::QwenRuntime(const std::filesystem::path& model_path, std::size_t context_length)
    : model_(model_path), tokenizer_(model_.info()), config_(read_config(model_.info(), context_length)),
      kv_cache_(config_.layer_count, config_.context_length, config_.query_heads,
                config_.kv_heads, read_head_dimension(model_.info(), config_)) {
    config_.head_dimension = read_head_dimension(model_.info(), config_);
    for (const auto& item : model_.info().tensors) tensors_.emplace(item.name, &item);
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
    return cpu_matvec(item, model_.tensor_data(item), input);
}

std::vector<float> QwenRuntime::forward_token(std::uint32_t token_id, std::size_t position) {
    if (position >= config_.context_length) throw std::out_of_range("posicao excede contexto configurado");
    auto hidden = cpu_embedding(tensor("token_embd.weight"),
                                model_.tensor_data(tensor("token_embd.weight")), token_id);
    for (std::size_t layer = 0; layer < config_.layer_count; ++layer) {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        const auto residual = hidden;
        auto normalized = hidden;
        const auto attention_norm = vector(prefix + "attn_norm.weight");
        cpu_rms_norm(normalized, attention_norm, config_.rms_norm_epsilon);

        auto query = matvec(prefix + "attn_q.weight", normalized);
        auto key = matvec(prefix + "attn_k.weight", normalized);
        auto value = matvec(prefix + "attn_v.weight", normalized);
        for (auto* projection : {&query, &key, &value}) {
            const auto suffix = projection == &query ? "attn_q.bias" : projection == &key ? "attn_k.bias" : "attn_v.bias";
            const auto bias_name = prefix + suffix;
            if (has_tensor(bias_name)) {
                const auto bias = vector(bias_name);
                if (bias.size() != projection->size()) throw std::runtime_error("bias/projecao com tamanhos diferentes: " + bias_name);
                for (std::size_t i = 0; i < bias.size(); ++i) (*projection)[i] += bias[i];
            }
        }

        if (config_.architecture == "qwen3") {
            const auto q_norm = vector(prefix + "attn_q_norm.weight");
            const auto k_norm = vector(prefix + "attn_k_norm.weight");
            for (std::size_t head = 0; head < config_.query_heads; ++head)
                cpu_rms_norm(std::span<float>(query).subspan(head * config_.head_dimension, config_.head_dimension), q_norm, config_.rms_norm_epsilon);
            for (std::size_t head = 0; head < config_.kv_heads; ++head)
                cpu_rms_norm(std::span<float>(key).subspan(head * config_.head_dimension, config_.head_dimension), k_norm, config_.rms_norm_epsilon);
        }
        cpu_rope(query, config_.query_heads, config_.head_dimension, position, config_.rope_frequency_base);
        cpu_rope(key, config_.kv_heads, config_.head_dimension, position, config_.rope_frequency_base);
        std::vector<float> attended(query.size());
        kv_cache_.append_and_attend(layer, position, query, key, value, attended);
        auto attention_output = matvec(prefix + "attn_output.weight", attended);
        if (attention_output.size() != residual.size()) throw std::runtime_error("saida de atencao com largura inesperada");
        for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = residual[i] + attention_output[i];

        const auto ffn_residual = hidden;
        normalized = hidden;
        const auto ffn_norm = vector(prefix + "ffn_norm.weight");
        cpu_rms_norm(normalized, ffn_norm, config_.rms_norm_epsilon);
        auto gate = matvec(prefix + "ffn_gate.weight", normalized);
        auto up = matvec(prefix + "ffn_up.weight", normalized);
        if (gate.size() != up.size()) throw std::runtime_error("gate e up com tamanhos diferentes");
        cpu_silu(gate);
        for (std::size_t i = 0; i < gate.size(); ++i) gate[i] *= up[i];
        auto down = matvec(prefix + "ffn_down.weight", gate);
        if (down.size() != ffn_residual.size()) throw std::runtime_error("saida MLP com largura inesperada");
        for (std::size_t i = 0; i < hidden.size(); ++i) hidden[i] = ffn_residual[i] + down[i];
    }

    const auto output_norm = vector("output_norm.weight");
    cpu_rms_norm(hidden, output_norm, config_.rms_norm_epsilon);
    const auto head = has_tensor("output.weight") ? "output.weight" : "token_embd.weight";
    return matvec(head, hidden);
}

} // namespace ynix_ai_engine
