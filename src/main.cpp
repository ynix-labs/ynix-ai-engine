#include "ynix_ai_engine/gguf.hpp"
#include "ynix_ai_engine/model.hpp"

#include "ynix_ai_engine/tokenizer.hpp"

#include "ynix_ai_engine/runtime.hpp"
#include "ynix_ai_engine/cpu.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <windows.h>
#include <psapi.h>

namespace {

std::filesystem::path utf8_path(const char* value) {
    const auto* begin = reinterpret_cast<const char8_t*>(value);
    return std::filesystem::path(std::u8string(begin, begin + std::char_traits<char>::length(value)));
}

std::string wide_to_utf8(const wchar_t* value) {
    const int required = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, nullptr, 0, nullptr, nullptr);
    if (required <= 0) throw std::runtime_error("nao foi possivel converter argumento Unicode para UTF-8");
    std::string converted(static_cast<std::size_t>(required), '\0');
    if (WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1,
                            converted.data(), required, nullptr, nullptr) <= 0)
        throw std::runtime_error("falha ao converter argumento Unicode para UTF-8");
    converted.resize(static_cast<std::size_t>(required - 1));
    return converted;
}

void usage() {
    std::cout << "Ynix AI Engine 0.2\n"
              << "Uso:\n"
              << "  \"Ynix AI Engine\" inspect <modelo.gguf> [--tensors|--validate|--metadata]\n"
              << "  \"Ynix AI Engine\" tokenize <modelo.gguf> <texto>\n"
              << "  \"Ynix AI Engine\" decode <modelo.gguf> <ids_csv>\n"
              << "  \"Ynix AI Engine\" score <modelo.gguf> <prompt> [top_k]\n"
              << "  \"Ynix AI Engine\" score-raw <modelo.gguf> <prompt_chatml> [top_k] [suffix_token_ids_csv]\n"
              << "  \"Ynix AI Engine\" dump-logits-raw <modelo.gguf> <prompt|-> <suffix_token_ids_csv> <saida.f32> [--context N] [--incremental] [--layer-trace arquivo]\n"
              << "  \"Ynix AI Engine\" generate <modelo.gguf> <prompt> [max_tokens] [--ids] [--prompt-ids] [--gpu-memory-limit-mib MiB]\n"
              << "  \"Ynix AI Engine\" benchmark <modelo.gguf> <prompt> [max_tokens=32] [runs=3] [--gpu-memory-limit-mib MiB]\n"
              << "  \"Ynix AI Engine\" vulkan-info\n"
              << "  \"Ynix AI Engine\" diagnostics\n"
              << "  \"Ynix AI Engine\" diagnose-first-layer-qkv <modelo.gguf> <token_id>\n";
}

std::size_t gpu_memory_limit_bytes(int argc, char** argv, int first_option) {
    constexpr auto bytes_per_mib = std::uint64_t{1024} * 1024;
    for (int i = first_option; i < argc; ++i) {
        if (std::string_view(argv[i]) != "--gpu-memory-limit-mib") continue;
        if (i + 1 >= argc) throw std::invalid_argument("--gpu-memory-limit-mib exige um valor");
        const auto mib = std::stoull(argv[++i]);
        if (mib > std::numeric_limits<std::size_t>::max() / bytes_per_mib)
            throw std::out_of_range("--gpu-memory-limit-mib excede o limite suportado");
        return static_cast<std::size_t>(mib * bytes_per_mib);
    }
    return 0;
}

std::optional<PROCESS_MEMORY_COUNTERS_EX> process_memory_counters() {
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(),
            reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters), sizeof(counters)))
        return std::nullopt;
    return counters;
}

bool has_option(int argc, char** argv, const std::string_view option) {
    for (int i = 1; i < argc; ++i) if (std::string_view(argv[i]) == option) return true;
    return false;
}

std::vector<std::uint32_t> parse_token_ids(std::string_view remaining) {
    std::vector<std::uint32_t> ids;
    if (remaining == "-") return ids;
    while (!remaining.empty()) {
        const auto comma = remaining.find(',');
        const auto part = remaining.substr(0, comma);
        if (part.empty()) throw std::invalid_argument("lista de IDs possui item vazio");
        const auto parsed = std::stoull(std::string(part));
        if (parsed > std::numeric_limits<std::uint32_t>::max())
            throw std::out_of_range("ID de token excede uint32");
        ids.push_back(static_cast<std::uint32_t>(parsed));
        if (comma == std::string_view::npos) break;
        remaining.remove_prefix(comma + 1);
    }
    return ids;
}
}

int run(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "vulkan-info") {
        try {
            ynix_ai_engine::VulkanBackend backend;
            constexpr double mebibyte = 1024.0 * 1024.0;
            std::cout << "Vulkan compute device: " << backend.device_name() << "\n"
                      << "Device-local heap size: " << std::fixed << std::setprecision(1)
                      << static_cast<double>(backend.device_local_memory_bytes()) / mebibyte << " MiB\n"
                      << "VK_EXT_memory_budget: "
                      << (backend.memory_budget_extension_supported() ? "supported" : "unavailable") << '\n'
                      << "Device-local budget: " << static_cast<double>(backend.device_local_memory_budget_bytes()) / mebibyte << " MiB\n"
                      << "Device-local usage: " << static_cast<double>(backend.device_local_memory_usage_bytes()) / mebibyte << " MiB\n"
                      << "Device-local available: " << static_cast<double>(backend.available_device_local_memory_bytes()) / mebibyte << " MiB\n"
                      << "Effective weight-cache limit: " << static_cast<double>(backend.weight_cache_budget_bytes()) / mebibyte << " MiB\n";
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "Vulkan indisponivel: " << error.what() << '\n';
            return 1;
        }
    }
    if (argc >= 2 && std::string(argv[1]) == "diagnostics") {
        std::cout << "CPU worker pool: " << ynix_ai_engine::cpu_worker_count() << " threads\n";
        try {
            ynix_ai_engine::VulkanBackend backend;
            std::cout << "Vulkan compute: " << backend.device_name() << '\n';
        } catch (const std::exception& error) {
            std::cout << "Vulkan compute unavailable: " << error.what() << '\n';
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "diagnose-first-layer-qkv") {
        try {
            const auto parsed_token = std::stoull(argv[3]);
            if (parsed_token > std::numeric_limits<std::uint32_t>::max())
                throw std::out_of_range("token_id excede uint32");
            ynix_ai_engine::QwenRuntime runtime{utf8_path(argv[2]), 64};
            const auto comparisons = runtime.diagnose_first_layer_qkv(static_cast<std::uint32_t>(parsed_token));
            std::cout << "Comparacao GEMV da layer 0 com a mesma ativacao CPU-RMSNormada; "
                         "Vulkan F32 contra CPU quantizada\n"
                      << "Tensor\tValues\tMax absolute error\tRMSE\n" << std::setprecision(9);
            for (const auto& item : comparisons)
                std::cout << item.tensor_name << '\t' << item.values << '\t'
                          << item.max_absolute_error << '\t' << item.rmse << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "score") {
        try {
            const std::size_t top_k = argc >= 5 ? std::stoull(argv[4]) : 10;
            if (top_k == 0) throw std::invalid_argument("top_k deve ser maior que zero");
            ynix_ai_engine::QwenRuntime runtime{utf8_path(argv[2]), 4096, gpu_memory_limit_bytes(argc, argv, 5)};
            const auto logits = runtime.evaluate_prompt({{"user", argv[3]}});
            std::vector<std::size_t> ids(logits.size());
            for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = i;
            const auto count = std::min(top_k, ids.size());
            std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count), ids.end(),
                [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
            const float maximum = *std::max_element(logits.begin(), logits.end());
            double total = 0.0;
            for (const auto value : logits) total += std::exp(static_cast<double>(value - maximum));
            const double log_normalizer = maximum + std::log(total);
            std::cout << "token_id\tlogit\tlogprob\n" << std::setprecision(10);
            for (std::size_t i = 0; i < count; ++i) {
                const auto id = ids[i];
                std::cout << id << '\t' << logits[id] << '\t' << (static_cast<double>(logits[id]) - log_normalizer) << '\n';
            }
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "score-raw") {
        try {
            const std::size_t top_k = argc >= 5 ? std::stoull(argv[4]) : 10;
            if (top_k == 0) throw std::invalid_argument("top_k deve ser maior que zero");
            ynix_ai_engine::QwenRuntime runtime{utf8_path(argv[2]), 4096, gpu_memory_limit_bytes(argc, argv, 6)};
            const auto suffix_ids = argc >= 6 ? parse_token_ids(argv[5]) : std::vector<std::uint32_t>{};
            const std::string_view prompt = std::string_view(argv[3]) == "-" ? std::string_view{} : argv[3];
            const auto logits = runtime.evaluate_raw_prompt(prompt, suffix_ids);
            std::vector<std::size_t> ids(logits.size());
            for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = i;
            const auto count = std::min(top_k, ids.size());
            std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(count), ids.end(),
                [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
            const float maximum = *std::max_element(logits.begin(), logits.end());
            double total = 0.0;
            for (const auto value : logits) total += std::exp(static_cast<double>(value - maximum));
            const double log_normalizer = maximum + std::log(total);
            std::cout << "token_id\tlogit\tlogprob\n" << std::setprecision(10);
            for (std::size_t i = 0; i < count; ++i) {
                const auto id = ids[i];
                std::cout << id << '\t' << logits[id] << '\t' << (static_cast<double>(logits[id]) - log_normalizer) << '\n';
            }
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 6 && std::string(argv[1]) == "dump-logits-raw") {
        try {
            if constexpr (std::endian::native != std::endian::little)
                throw std::runtime_error("dump-logits-raw requer host little-endian");
            if (!std::numeric_limits<float>::is_iec559)
                throw std::runtime_error("dump-logits-raw requer float IEEE-754");
            const auto suffix_ids = parse_token_ids(argv[4]);
            std::size_t context = 4096;
            std::optional<std::filesystem::path> layer_trace_path;
            const bool incremental = has_option(argc, argv, "--incremental");
            for (int i = 6; i < argc; ++i) {
                if (std::string_view(argv[i]) == "--context") {
                    if (i + 1 >= argc) throw std::invalid_argument("--context exige um valor");
                    context = std::stoull(argv[++i]);
                    if (context == 0) throw std::invalid_argument("--context deve ser maior que zero");
                } else if (std::string_view(argv[i]) == "--layer-trace") {
                    if (i + 1 >= argc) throw std::invalid_argument("--layer-trace exige um caminho");
                    layer_trace_path = utf8_path(argv[++i]);
                }
            }
            const auto budget = gpu_memory_limit_bytes(argc, argv, 6);
            ynix_ai_engine::QwenRuntime runtime{utf8_path(argv[2]), context, budget};
            const std::string_view prompt = std::string_view(argv[3]) == "-" ? std::string_view{} : argv[3];
            std::vector<float> logits;
            std::vector<std::vector<float>> layer_outputs;
            if (incremental) {
                auto diagnostic = runtime.evaluate_incremental_raw_prompt(prompt, suffix_ids);
                logits = std::move(diagnostic.logits);
                layer_outputs = std::move(diagnostic.layer_outputs);
            } else {
                if (layer_trace_path)
                    throw std::invalid_argument("--layer-trace exige a opcao --incremental");
                logits = runtime.evaluate_raw_prompt(prompt, suffix_ids);
            }
            std::ofstream output(utf8_path(argv[5]), std::ios::binary | std::ios::trunc);
            if (!output) throw std::runtime_error("nao foi possivel criar arquivo de logits");
            output.write(reinterpret_cast<const char*>(logits.data()),
                         static_cast<std::streamsize>(logits.size() * sizeof(float)));
            if (!output) throw std::runtime_error("falha ao gravar arquivo de logits");
            std::cout << "Logits F32 little-endian gravados: " << logits.size() << '\n';
            if (layer_trace_path) {
                if (layer_outputs.size() != runtime.config().layer_count)
                    throw std::runtime_error("captura de camadas incompleta no backend");
                std::ofstream trace(*layer_trace_path, std::ios::binary | std::ios::trunc);
                if (!trace) throw std::runtime_error("nao foi possivel criar arquivo de trace");
                const std::array<std::uint32_t, 3> header{
                    1u, static_cast<std::uint32_t>(layer_outputs.size()),
                    static_cast<std::uint32_t>(runtime.config().hidden_size)};
                trace.write(reinterpret_cast<const char*>(header.data()),
                            static_cast<std::streamsize>(header.size() * sizeof(std::uint32_t)));
                for (const auto& values : layer_outputs) {
                    if (values.size() != runtime.config().hidden_size)
                        throw std::runtime_error("largura de camada incorreta no trace");
                    trace.write(reinterpret_cast<const char*>(values.data()),
                                static_cast<std::streamsize>(values.size() * sizeof(float)));
                }
                if (!trace) throw std::runtime_error("falha ao gravar trace de camadas");
                std::cout << "Ativacoes F32 por camada gravadas: " << layer_outputs.size() << '\n';
            }
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "generate") {
        try {
            const std::size_t max_tokens = argc >= 5 ? std::stoull(argv[4]) : 32;
            const bool show_ids = has_option(argc, argv, "--ids");
            const bool show_prompt_ids = has_option(argc, argv, "--prompt-ids");
            const bool show_perf = has_option(argc, argv, "--perf");
            ynix_ai_engine::QwenRuntime runtime{utf8_path(argv[2]), 4096, gpu_memory_limit_bytes(argc, argv, 5)};
            ynix_ai_engine::GenerationOptions options;
            options.max_tokens = max_tokens;
            options.temperature = 0.0f;
            const auto result = runtime.generate({{"user", argv[3]}}, options);
            std::cout << result.text;
            if (show_ids) {
                std::cout << "\nGenerated IDs:";
                for (const auto id : result.token_ids) std::cout << ' ' << id;
            }
            if (show_prompt_ids) {
                const auto prompt = ynix_ai_engine::format_chat_prompt({{"user", argv[3]}}, runtime.model_info());
                const auto prompt_ids = runtime.tokenizer().encode(prompt);
                std::cout << "\nPrompt IDs:";
                for (const auto id : prompt_ids) std::cout << ' ' << id;
            }
            if (show_perf) {
                const double prefill_rate = result.prefill_seconds > 0.0
                    ? static_cast<double>(result.prompt_tokens) / result.prefill_seconds : 0.0;
                const double decode_rate = result.decode_seconds > 0.0
                    ? static_cast<double>(result.token_ids.size()) / result.decode_seconds : 0.0;
                std::cout << "\n\nPerformance:\n"
                          << std::fixed << std::setprecision(2)
                          << "  Prompt: " << result.prompt_tokens << " tokens in " << result.prefill_seconds
                          << " s (" << prefill_rate << " tokens/s)\n"
                          << "  Decode: " << result.token_ids.size() << " tokens in " << result.decode_seconds
                          << " s (" << decode_rate << " tokens/s)\n"
                          << "  Vulkan batch submissions: " << result.gpu_batch_submissions << '\n'
                          << "  Fused Vulkan MLP submissions: " << result.gpu_fused_mlp_submissions << '\n'
                          << "  Vulkan attention batches: " << result.gpu_attention_batches << '\n'
                          << "  Vulkan attention tokens: " << result.gpu_attention_tokens << '\n'
                          << "  CPU attention tokens: " << result.cpu_attention_tokens << '\n'
                          << "  Vulkan single matvec calls: " << result.gpu_single_matvec_calls << '\n'
                          << "  CPU matvec fallbacks: " << result.cpu_matvec_fallbacks << '\n'
                          << "  Vulkan queue submissions: " << result.vulkan_queue_submissions << '\n'
                          << "  Vulkan fence waits: " << result.vulkan_fence_waits << '\n'
                          << "  Vulkan weight-upload submissions: " << result.vulkan_weight_upload_submissions << '\n'
                          << "  Prefill queue submissions / waits: " << result.prefill_vulkan_queue_submissions
                          << " / " << result.prefill_vulkan_fence_waits << '\n'
                          << "  Decode forward steps: " << result.decode_forward_tokens << '\n'
                          << "  Decode queue submissions / waits: " << result.decode_vulkan_queue_submissions
                          << " / " << result.decode_vulkan_fence_waits;
            }
            std::cout << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "benchmark") {
        try {
            const auto max_tokens = argc >= 5 ? std::stoull(argv[4]) : std::size_t{32};
            const auto runs = argc >= 6 ? std::stoull(argv[5]) : std::size_t{3};
            if (max_tokens == 0 || runs == 0 || runs > 100)
                throw std::invalid_argument("max_tokens e runs devem ser positivos; runs nao pode exceder 100");

            ynix_ai_engine::QwenRuntime runtime{utf8_path(argv[2]), 4096, gpu_memory_limit_bytes(argc, argv, 6)};
            ynix_ai_engine::GenerationOptions options;
            options.max_tokens = max_tokens;
            options.temperature = 0.0f;
            std::vector<double> prefill_rates;
            std::vector<double> decode_rates;
            std::vector<std::uint32_t> expected_ids;
            prefill_rates.reserve(runs);
            decode_rates.reserve(runs);

            std::cout << "Deterministic greedy benchmark; one model instance, " << runs << " run(s).\n";
            if (gpu_memory_limit_bytes(argc, argv, 6) > 0)
                std::cout << "Configured Vulkan weight-cache limit: "
                          << gpu_memory_limit_bytes(argc, argv, 6) / (1024 * 1024) << " MiB\n";
            std::cout << "Run\tPrompt tokens/s\tDecode tokens/s\tPrompt seconds\tDecode seconds"
                         "\tVulkan batches\tFused MLP\tGPU attention batches\tGPU attention tokens\tCPU attention tokens"
                         "\tVulkan singles\tCPU fallbacks"
                         "\tPrefill submits\tPrefill waits\tDecode submits\tDecode waits"
                         "\tDecode steps\tWeight uploads\n";
            for (std::size_t run_index = 0; run_index < runs; ++run_index) {
                const auto result = runtime.generate({{"user", argv[3]}}, options);
                if (run_index == 0) expected_ids = result.token_ids;
                else if (result.token_ids != expected_ids)
                    throw std::runtime_error("greedy token IDs changed between benchmark repetitions");
                const double prompt_rate = result.prefill_seconds > 0.0
                    ? static_cast<double>(result.prompt_tokens) / result.prefill_seconds : 0.0;
                const double decode_rate = result.decode_seconds > 0.0
                    ? static_cast<double>(result.token_ids.size()) / result.decode_seconds : 0.0;
                prefill_rates.push_back(prompt_rate);
                decode_rates.push_back(decode_rate);
                std::cout << (run_index + 1) << '\t' << std::fixed << std::setprecision(2)
                          << prompt_rate << '\t' << decode_rate << '\t'
                          << result.prefill_seconds << '\t' << result.decode_seconds << '\t'
                          << result.gpu_batch_submissions << '\t' << result.gpu_fused_mlp_submissions << '\t'
                          << result.gpu_attention_batches << '\t' << result.gpu_attention_tokens << '\t'
                          << result.cpu_attention_tokens << '\t'
                          << result.gpu_single_matvec_calls << '\t'
                          << result.cpu_matvec_fallbacks << '\t'
                          << result.prefill_vulkan_queue_submissions << '\t'
                          << result.prefill_vulkan_fence_waits << '\t'
                          << result.decode_vulkan_queue_submissions << '\t'
                          << result.decode_vulkan_fence_waits << '\t'
                          << result.decode_forward_tokens << '\t'
                          << result.vulkan_weight_upload_submissions << '\n';
                if (run_index == 0) std::cout << "Sample response: " << result.text << '\n';
            }

            const auto steady_begin = runs > 1 ? std::size_t{1} : std::size_t{0};
            const auto steady_count = runs - steady_begin;
            const double mean_prefill = std::accumulate(prefill_rates.begin() + static_cast<std::ptrdiff_t>(steady_begin),
                prefill_rates.end(), 0.0) / static_cast<double>(steady_count);
            const double mean_decode = std::accumulate(decode_rates.begin() + static_cast<std::ptrdiff_t>(steady_begin),
                decode_rates.end(), 0.0) / static_cast<double>(steady_count);
            std::cout << "Steady mean (excluding first warm-up run when available): prompt "
                      << mean_prefill << " tokens/s; decode " << mean_decode << " tokens/s\n"
                      << "Greedy token IDs repeated identically across all runs (" << expected_ids.size() << " tokens).\n";
            constexpr double mebibyte = 1024.0 * 1024.0;
            if (const auto memory = process_memory_counters()) {
                std::cout << "Peak process working set: " << std::fixed << std::setprecision(1)
                          << static_cast<double>(memory->PeakWorkingSetSize) / mebibyte << " MiB\n"
                          << "Peak private commit: " << static_cast<double>(memory->PrivateUsage) / mebibyte
                          << " MiB\n";
            } else {
                std::cout << "Process memory counters unavailable.\n";
            }
            if (runtime.vulkan_available()) {
                std::cout << "Vulkan cached weight allocations: "
                          << static_cast<double>(runtime.gpu_cached_weight_bytes()) / mebibyte << " MiB\n"
                          << "Vulkan peak device-local allocations: "
                          << static_cast<double>(runtime.gpu_peak_device_local_allocation_bytes()) / mebibyte
                          << " MiB (engine allocations only; excludes other GPU processes)\n";
                const auto print_shader_stats = [&](const char* name, bool prefill) {
                    const auto stats = runtime.gpu_quantized_shader_statistics(prefill);
                    if (!stats) return;
                    std::cout << "Quantized GEMV " << name << " shader: " << stats->vgprs << " VGPR, "
                              << stats->sgprs << " SGPR, " << stats->lds_bytes << " LDS bytes, "
                              << stats->scratch_bytes << " scratch bytes; workgroup "
                              << stats->workgroup_size[0] << 'x' << stats->workgroup_size[1] << 'x'
                              << stats->workgroup_size[2] << "\n";
                };
                print_shader_stats("decode", false);
                print_shader_stats("prefill", true);
            } else {
                std::cout << "Vulkan device-local allocation metrics unavailable (backend not initialized).\n";
            }
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "tokenize") {
        try {
            const auto info = ynix_ai_engine::read_gguf(utf8_path(argv[2]));
            const ynix_ai_engine::GgufTokenizer tokenizer(info);
            const auto ids = tokenizer.encode(argv[3]);
            std::cout << "Vocabulario: " << tokenizer.vocabulary_size() << " tokens\nIDs:";
            for (const auto id : ids) std::cout << ' ' << id;
            std::cout << "\nTexto decodificado: " << tokenizer.decode(ids) << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "decode") {
        try {
            const auto info = ynix_ai_engine::read_gguf(utf8_path(argv[2]));
            const ynix_ai_engine::GgufTokenizer tokenizer(info);
            const auto ids = parse_token_ids(argv[3]);
            const auto decoded = tokenizer.decode(ids);
            std::cout << "IDs:";
            for (const auto id : ids) std::cout << ' ' << id;
            std::cout << "\nTexto decodificado: " << decoded << "\nBytes UTF-8:";
            for (const auto value : decoded)
                std::cout << ' ' << std::hex << std::setw(2) << std::setfill('0')
                          << static_cast<unsigned int>(static_cast<unsigned char>(value));
            std::cout << std::dec << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc < 3 || std::string(argv[1]) != "inspect") { usage(); return 2; }
    const bool show_tensors = argc > 3 && std::string(argv[3]) == "--tensors";
    const bool validate = argc > 3 && std::string(argv[3]) == "--validate";
    const bool show_metadata = argc > 3 && std::string(argv[3]) == "--metadata";
    try {
        const auto info = ynix_ai_engine::read_gguf(utf8_path(argv[2]));
        std::cout << "GGUF v" << info.version << " | " << info.file_size << " bytes | "
                  << info.tensors.size() << " tensors\n";
        for (const auto& [key, value] : info.metadata) {
            if (show_metadata || key.rfind("general.", 0) == 0 || key.find(".block_count") != std::string::npos ||
                key.find(".embedding_length") != std::string::npos || key.find(".context_length") != std::string::npos ||
                key.find(".head_count") != std::string::npos || key.find("tokenizer.ggml.model") == 0) {
                std::cout << key << " = " << ynix_ai_engine::metadata_to_string(value) << '\n';
            }
        }
        std::cout << "Dados dos tensores: offset " << info.data_offset << " (alinhamento GGUF)\n";
        if (validate) {
            const ynix_ai_engine::MappedGguf model{utf8_path(argv[2])};
            std::cout << "Validacao estrutural: " << model.info().tensors.size()
                      << " tensores dentro dos limites; pesos acessiveis por mapeamento de memoria.\n";
        }
        if (show_tensors) {
            for (const auto& tensor : info.tensors) {
                std::cout << tensor.name << " [";
                for (std::size_t i = 0; i < tensor.dimensions.size(); ++i) {
                    if (i) std::cout << 'x';
                    std::cout << tensor.dimensions[i];
                }
                std::cout << "] " << ynix_ai_engine::tensor_type_name(tensor.type) << " "
                          << ynix_ai_engine::tensor_byte_size(tensor) << " bytes +"
                          << tensor.relative_data_offset << '\n';
            }
        }
    } catch (const std::exception& error) {
        std::cerr << "Erro: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

int wmain(int argc, wchar_t** wide_argv) {
    SetConsoleOutputCP(CP_UTF8);
    std::vector<std::string> utf8_arguments;
    utf8_arguments.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) utf8_arguments.push_back(wide_to_utf8(wide_argv[i]));
    std::vector<char*> arguments;
    arguments.reserve(utf8_arguments.size());
    for (auto& argument : utf8_arguments) arguments.push_back(argument.data());
    return run(argc, arguments.data());
}
