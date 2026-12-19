#include "ynix_ai_engine/json.hpp"
#include "ynix_ai_engine/runtime.hpp"

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using ynix_ai_engine::JsonValue;

struct HttpRequest {
    std::string method;
    std::string path;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
};

struct HttpResponse {
    int status{200};
    std::string body;
    std::string content_type{"application/json; charset=utf-8"};
};

struct SocketGuard {
    SOCKET value{INVALID_SOCKET};
    ~SocketGuard() { if (value != INVALID_SOCKET) closesocket(value); }
};

std::string utf8(const wchar_t* value) {
    const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, nullptr, 0, nullptr, nullptr);
    if (size <= 0) throw std::runtime_error("invalid Unicode command-line argument");
    std::string result(static_cast<std::size_t>(size), '\0');
    if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, value, -1, result.data(), size, nullptr, nullptr))
        throw std::runtime_error("failed to convert command-line argument to UTF-8");
    result.resize(static_cast<std::size_t>(size - 1));
    return result;
}

std::size_t memory_limit_bytes(const wchar_t* value) {
    const auto mib = std::stoull(value);
    constexpr auto bytes_per_mib = std::uint64_t{1024} * 1024;
    if (mib > std::numeric_limits<std::size_t>::max() / bytes_per_mib)
        throw std::out_of_range("--gpu-memory-limit-mib exceeds addressable size");
    return static_cast<std::size_t>(mib * bytes_per_mib);
}

std::string lower_ascii(std::string value) {
    for (auto& c : value) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    return value;
}

std::string trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

HttpRequest read_request(SOCKET socket) {
    constexpr std::size_t max_header = 16 * 1024;
    constexpr std::size_t max_body = 1024 * 1024;
    std::string bytes;
    std::size_t header_end = std::string::npos;
    std::size_t content_length = 0;
    char buffer[8192];
    for (;;) {
        const int got = recv(socket, buffer, sizeof(buffer), 0);
        if (got == SOCKET_ERROR) throw std::runtime_error("socket receive failed");
        if (got == 0) throw std::runtime_error("client closed connection before request completed");
        bytes.append(buffer, static_cast<std::size_t>(got));
        if (bytes.size() > max_header + max_body) throw std::runtime_error("HTTP request exceeds size limit");
        if (header_end == std::string::npos) {
            header_end = bytes.find("\r\n\r\n");
            if (header_end == std::string::npos) {
                if (bytes.size() > max_header) throw std::runtime_error("HTTP headers exceed size limit");
                continue;
            }
            const auto header_text = bytes.substr(0, header_end);
            std::istringstream lines(header_text);
            std::string line;
            std::getline(lines, line);
            while (std::getline(lines, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                if (lower_ascii(trim(line.substr(0, colon))) == "content-length") {
                    const auto text = trim(line.substr(colon + 1));
                    std::size_t parsed = 0;
                    content_length = std::stoull(text, &parsed);
                    if (parsed != text.size() || content_length > max_body) throw std::runtime_error("invalid or oversized Content-Length");
                }
            }
        }
        if (bytes.size() >= header_end + 4 + content_length) break;
    }

    const auto request_line_end = bytes.find("\r\n");
    if (request_line_end == std::string::npos || request_line_end > header_end) throw std::runtime_error("malformed HTTP request line");
    std::istringstream request_line(bytes.substr(0, request_line_end));
    HttpRequest request;
    std::string version;
    if (!(request_line >> request.method >> request.path >> version) || version.rfind("HTTP/", 0) != 0)
        throw std::runtime_error("malformed HTTP request line");

    std::size_t line_start = request_line_end + 2;
    while (line_start < header_end) {
        const auto line_end = bytes.find("\r\n", line_start);
        const auto end = line_end == std::string::npos || line_end > header_end ? header_end : line_end;
        const auto colon = bytes.find(':', line_start);
        if (colon != std::string::npos && colon < end)
            request.headers.insert_or_assign(lower_ascii(trim(bytes.substr(line_start, colon - line_start))),
                                             trim(bytes.substr(colon + 1, end - colon - 1)));
        if (end == header_end) break;
        line_start = end + 2;
    }
    request.body = bytes.substr(header_end + 4, content_length);
    return request;
}

JsonValue json_object(JsonValue::Object values) { return JsonValue{std::move(values)}; }
JsonValue json_string(std::string value) { return JsonValue{std::move(value)}; }
JsonValue json_number(std::uint64_t value) { return JsonValue{static_cast<double>(value)}; }

HttpResponse json_response(int status, JsonValue value) {
    return {status, ynix_ai_engine::serialize_json(value), "application/json; charset=utf-8"};
}

HttpResponse error_response(int status, const std::string& message) {
    return json_response(status, json_object({{"error", json_object({{"message", json_string(message)},
                                                                       {"type", json_string("api_error")}})}}));
}

bool send_bytes(SOCKET client, std::string_view bytes) {
    std::size_t offset = 0;
    while (offset < bytes.size()) {
        const auto remaining = bytes.size() - offset;
        const int count = static_cast<int>(std::min<std::size_t>(remaining, static_cast<std::size_t>(INT_MAX)));
        const int sent = send(client, bytes.data() + offset, count, 0);
        if (sent == SOCKET_ERROR || sent == 0) return false;
        offset += static_cast<std::size_t>(sent);
    }
    return true;
}

bool send_sse_event(SOCKET client, const JsonValue& value) {
    const auto payload = "data: " + ynix_ai_engine::serialize_json(value) + "\n\n";
    return send_bytes(client, payload);
}

bool begin_sse(SOCKET client) {
    constexpr std::string_view headers =
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache, no-transform\r\nConnection: close\r\n"
        "X-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n";
    return send_bytes(client, headers);
}

std::uint64_t metadata_integer(const ynix_ai_engine::GgufInfo& info, const std::string& key,
                              std::uint64_t fallback = 0) {
    const auto* value = info.find_metadata(key);
    if (const auto* number = value ? std::get_if<std::uint64_t>(value) : nullptr) return *number;
    if (const auto* number = value ? std::get_if<std::int64_t>(value) : nullptr; number && *number >= 0)
        return static_cast<std::uint64_t>(*number);
    return fallback;
}

std::string metadata_string(const ynix_ai_engine::GgufInfo& info, const std::string& key,
                            std::string fallback = {}) {
    const auto* value = info.find_metadata(key);
    if (const auto* string = value ? std::get_if<std::string>(value) : nullptr) return *string;
    return fallback;
}

std::uint64_t parameter_count(const ynix_ai_engine::GgufInfo& info) {
    if (const auto declared = metadata_integer(info, "general.parameter_count")) return declared;
    std::uint64_t total = 0;
    for (const auto& tensor : info.tensors) {
        std::uint64_t count = 1;
        for (const auto dimension : tensor.dimensions) {
            if (dimension && count > UINT64_MAX / dimension) return 0;
            count *= dimension;
        }
        if (count > UINT64_MAX - total) return 0;
        total += count;
    }
    return total;
}

std::string quantization_name(const std::string& model_name, const ynix_ai_engine::GgufInfo& info) {
    static const std::vector<std::string> known{
        "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
        "Q2_K", "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q4_K_M", "Q4_K_S", "Q4_K", "Q5_K_M",
        "Q5_K_S", "Q5_K", "Q6_K", "Q8_0", "Q5_0", "Q5_1", "Q4_0", "Q4_1", "F16", "F32"
    };
    for (const auto& name : known) if (model_name.find(name) != std::string::npos) return name;
    std::unordered_map<std::uint32_t, std::size_t> counts;
    for (const auto& tensor : info.tensors) ++counts[tensor.type];
    if (counts.empty()) return "desconhecida";
    const auto dominant = std::max_element(counts.begin(), counts.end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });
    return ynix_ai_engine::tensor_type_name(dominant->first) + " (tipo predominante)";
}

std::string human_parameters(std::uint64_t count) {
    if (!count) return "nao informado";
    std::ostringstream value;
    value.precision(2);
    value << std::fixed << (static_cast<double>(count) / 1'000'000'000.0) << "B";
    return value.str();
}

JsonValue model_details(const ynix_ai_engine::QwenRuntime& runtime, const std::string& served_model) {
    const auto& info = runtime.model_info();
    const auto& config = runtime.config();
    const auto parameters = parameter_count(info);
    const auto quantization = quantization_name(served_model, info);
    const auto family = config.architecture;
    JsonValue::Array families{json_string(family)};
    JsonValue::Object details{
        {"format", json_string("gguf")}, {"family", json_string(family)},
        {"families", JsonValue{std::move(families)}}, {"parameter_size", json_string(human_parameters(parameters))},
        {"quantization_level", json_string(quantization)}, {"vocabulary_size", json_number(runtime.tokenizer().vocabulary_size())},
        {"base_model_name", json_string(metadata_string(info, "general.name", served_model))},
        {"tokenizer", json_string(metadata_string(info, "tokenizer.ggml.model", "desconhecido"))},
        {"context_length", json_number(config.context_length)}, {"hidden_size", json_number(config.hidden_size)},
        {"model_context_length", json_number(metadata_integer(info, config.architecture + ".context_length", config.context_length))},
        {"layers", json_number(config.layer_count)}, {"attention_heads", json_number(config.query_heads)},
        {"kv_heads", json_number(config.kv_heads)}
    };
    return json_object(std::move(details));
}

JsonValue model_metadata(const ynix_ai_engine::QwenRuntime& runtime, const std::string& served_model) {
    const auto& info = runtime.model_info();
    const auto& config = runtime.config();
    const auto parameters = parameter_count(info);
    const auto quantization = quantization_name(served_model, info);
    JsonValue::Object architecture{
        {"name", json_string(config.architecture)}, {"layers", json_number(config.layer_count)},
        {"hidden_size", json_number(config.hidden_size)}, {"attention_heads", json_number(config.query_heads)},
        {"kv_heads", json_number(config.kv_heads)}
    };
    JsonValue::Object context{
        {"active", json_number(config.context_length)},
        {"model_limit", json_number(metadata_integer(info, config.architecture + ".context_length", config.context_length))}
    };
    JsonValue::Object tokenizer{
        {"model", json_string(metadata_string(info, "tokenizer.ggml.model", "desconhecido"))},
        {"vocabulary_size", json_number(runtime.tokenizer().vocabulary_size())}
    };
    return json_object({
        {"base_model_name", json_string(metadata_string(info, "general.name", served_model))},
        {"format", json_string("gguf")}, {"quantization", json_string(quantization)},
        {"size_bytes", json_number(info.file_size)}, {"parameter_count", json_number(parameters)},
        {"parameter_size", json_string(human_parameters(parameters))},
        {"architecture", json_object(std::move(architecture))},
        {"context", json_object(std::move(context))}, {"tokenizer", json_object(std::move(tokenizer))}
    });
}

bool secure_equal(std::string_view a, std::string_view b) {
    std::size_t difference = a.size() ^ b.size();
    const auto n = std::max(a.size(), b.size());
    for (std::size_t i = 0; i < n; ++i) {
        const auto left = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
        const auto right = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
        difference |= left ^ right;
    }
    return difference == 0;
}

std::size_t number_option(const JsonValue& body, const char* key, std::size_t fallback, std::size_t max_value) {
    const auto* value = body.find(key);
    if (!value) return fallback;
    const auto* number = value->number();
    if (!number || *number < 0 || std::floor(*number) != *number || *number > static_cast<double>(max_value))
        throw std::invalid_argument(std::string("invalid integer field: ") + key);
    return static_cast<std::size_t>(*number);
}

float float_option(const JsonValue& body, const char* key, float fallback) {
    const auto* value = body.find(key);
    if (!value) return fallback;
    const auto* number = value->number();
    if (!number || !std::isfinite(*number)) throw std::invalid_argument(std::string("invalid numeric field: ") + key);
    const auto result = static_cast<float>(*number);
    if (!std::isfinite(result) || (*number != 0.0 && result == 0.0f))
        throw std::invalid_argument(std::string("numeric field out of range: ") + key);
    return result;
}

std::uint64_t uint64_option(const JsonValue& body, const char* key, std::uint64_t fallback) {
    const auto* value = body.find(key);
    if (!value) return fallback;
    const auto* number = value->number();
    // JSON numbers are parsed as double, so accept only the exactly representable integer range.
    constexpr double max_exact_integer = 9007199254740991.0;
    if (!number || !std::isfinite(*number) || *number < 0.0 || std::floor(*number) != *number ||
        *number > max_exact_integer)
        throw std::invalid_argument(std::string("invalid integer field: ") + key);
    return static_cast<std::uint64_t>(*number);
}

HttpResponse handle_request(const HttpRequest& request, ynix_ai_engine::QwenRuntime& runtime,
                            const std::string& configured_key, const std::string& served_model,
                            SOCKET client, bool& response_started) {
    if (request.method == "OPTIONS") {
        return {204, {}, "application/json; charset=utf-8"};
    }
    if (request.method == "GET" && request.path == "/health")
        return json_response(200, json_object({{"status", json_string("ok")}, {"model_loaded", JsonValue{true}}}));

    if (!configured_key.empty()) {
        const auto found = request.headers.find("authorization");
        const std::string expected = "Bearer " + configured_key;
        if (found == request.headers.end() || !secure_equal(found->second, expected))
            return error_response(401, "missing or invalid bearer token");
    }

    if (request.method == "GET" && request.path == "/v1/models") {
        JsonValue::Object model{{"id", json_string(served_model)}, {"object", json_string("model")},
            {"owned_by", json_string("ynix-labs")},
            {"metadata", model_metadata(runtime, served_model)}};
        JsonValue::Array models{json_object(std::move(model))};
        return json_response(200, json_object({{"object", json_string("list")}, {"data", JsonValue{std::move(models)}}}));
    }
    if (request.method == "GET" && request.path == "/api/tags") {
        const auto& info = runtime.model_info();
        JsonValue::Object model{{"name", json_string(served_model)}, {"model", json_string(served_model)},
            {"size", json_number(info.file_size)}, {"digest", json_string("")},
            {"details", model_details(runtime, served_model)}};
        JsonValue::Array models{json_object(std::move(model))};
        return json_response(200, json_object({{"models", JsonValue{std::move(models)}}}));
    }
    if (request.method != "POST" || (request.path != "/v1/chat/completions" && request.path != "/v1/completions"))
        return error_response(404, "unknown endpoint");

    const auto body = ynix_ai_engine::parse_json(request.body);
    const auto* stream_option = body.find("stream");
    const bool streaming = stream_option && stream_option->boolean() && *stream_option->boolean();

    std::vector<ynix_ai_engine::ChatMessage> messages;
    if (request.path == "/v1/chat/completions") {
        const auto* array_value = body.find("messages");
        const auto* array = array_value ? array_value->array() : nullptr;
        if (!array || array->empty()) return error_response(400, "messages must be a non-empty array");
        for (const auto& item : *array) {
            const auto* role = item.find("role");
            const auto* content = item.find("content");
            if (!role || !role->string() || !content || !content->string())
                return error_response(400, "each message requires string role and content fields");
            messages.push_back({*role->string(), *content->string()});
        }
    } else {
        const auto* prompt = body.find("prompt");
        if (!prompt || !prompt->string()) return error_response(400, "prompt must be a string");
        messages.push_back({"user", *prompt->string()});
    }

    ynix_ai_engine::GenerationOptions options;
    options.max_tokens = number_option(body, "max_tokens", 32, runtime.config().context_length);
    options.top_k = number_option(body, "top_k", 40, 1000000);
    options.temperature = float_option(body, "temperature", 0.0f);
    options.top_p = float_option(body, "top_p", 1.0f);
    options.seed = uint64_option(body, "seed", 0);
    if (options.temperature < 0.0f || !(options.top_p > 0.0f && options.top_p <= 1.0f))
        return error_response(400, "temperature must be non-negative and top_p must be in (0, 1]");

    static std::atomic_uint64_t request_number{0};
    const auto id = "ynix-" + std::to_string(++request_number);
    if (streaming) {
        if (!begin_sse(client)) { response_started = true; return {}; }
        response_started = true;
        const bool chat = request.path == "/v1/chat/completions";
        const auto object_type = chat ? "chat.completion.chunk" : "text_completion";
        if (chat && !send_sse_event(client, json_object({{"id", json_string(id)},
                {"object", json_string(object_type)}, {"model", json_string(served_model)},
                {"choices", JsonValue{JsonValue::Array{json_object({{"index", json_number(0)},
                    {"delta", json_object({{"role", json_string("assistant")}})}, {"finish_reason", JsonValue{nullptr}}})}}}})))
            return {};
        const auto result = runtime.generate(messages, options, [&](std::string_view piece) {
            JsonValue::Object choice{{"index", json_number(0)}, {"finish_reason", JsonValue{nullptr}}};
            if (chat) choice.emplace("delta", json_object({{"content", json_string(std::string(piece))}}));
            else choice.emplace("text", json_string(std::string(piece)));
            if (!send_sse_event(client, json_object({{"id", json_string(id)}, {"object", json_string(object_type)},
                    {"model", json_string(served_model)}, {"choices", JsonValue{JsonValue::Array{json_object(std::move(choice))}}}})))
                throw std::runtime_error("cliente encerrou a conexao de streaming");
        });
        JsonValue::Object final_choice{{"index", json_number(0)}, {"finish_reason", json_string(result.finish_reason)}};
        if (chat) final_choice.emplace("delta", json_object({}));
        else final_choice.emplace("text", json_string(""));
        send_sse_event(client, json_object({{"id", json_string(id)}, {"object", json_string(object_type)},
            {"model", json_string(served_model)}, {"choices", JsonValue{JsonValue::Array{json_object(std::move(final_choice))}}}}));
        send_bytes(client, "data: [DONE]\n\n");
        return {};
    }

    const auto result = runtime.generate(messages, options);
    JsonValue::Array choices;
    if (request.path == "/v1/chat/completions") {
        JsonValue::Object message{{"role", json_string("assistant")}, {"content", json_string(result.text)}};
        choices.push_back(json_object({{"index", json_number(0)}, {"message", json_object(std::move(message))},
                                       {"finish_reason", json_string(result.finish_reason)}}));
        return json_response(200, json_object({{"id", json_string(id)}, {"object", json_string("chat.completion")},
            {"model", json_string(served_model)}, {"choices", JsonValue{std::move(choices)}},
            {"usage", json_object({{"completion_tokens", json_number(result.token_ids.size())}})}}));
    }
    choices.push_back(json_object({{"index", json_number(0)}, {"text", json_string(result.text)},
                                   {"finish_reason", json_string(result.finish_reason)}}));
    return json_response(200, json_object({{"id", json_string(id)}, {"object", json_string("text_completion")},
        {"model", json_string(served_model)}, {"choices", JsonValue{std::move(choices)}}}));
}

void send_response(SOCKET client, const HttpResponse& response) {
    static const std::unordered_map<int, std::string> status_text{
        {200, "OK"}, {204, "No Content"}, {400, "Bad Request"}, {401, "Unauthorized"},
        {404, "Not Found"}, {405, "Method Not Allowed"}, {413, "Payload Too Large"}, {500, "Internal Server Error"}
    };
    const auto text = status_text.find(response.status);
    const auto phrase = text == status_text.end() ? "Error" : text->second;
    std::ostringstream header;
    header << "HTTP/1.1 " << response.status << ' ' << phrase << "\r\n"
           << "Content-Type: " << response.content_type << "\r\n"
           << "Content-Length: " << response.body.size() << "\r\n"
           << "Connection: close\r\n"
           << "Access-Control-Allow-Origin: *\r\n"
           << "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
           << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n";
    const auto output = header.str() + response.body;
    std::size_t offset = 0;
    while (offset < output.size()) {
        const int sent = send(client, output.data() + offset, static_cast<int>(output.size() - offset), 0);
        if (sent == SOCKET_ERROR || sent == 0) return;
        offset += static_cast<std::size_t>(sent);
    }
}

void print_usage() {
    std::cout << "Ynix AI Engine Server\n"
              << "Uso: \"Ynix AI Engine Server\" --model <arquivo.gguf> [--host 127.0.0.1] [--port 8080] [--context 4096] [--gpu-memory-limit-mib <MiB>] [--api-key <chave>]\n"
              << "O cache GPU padrao usa ate 75% do orcamento local disponivel; o excedente usa CPU.\n";
}

int server_main(int argc, wchar_t** argv) {
    std::filesystem::path model_path;
    std::string host = "127.0.0.1";
    std::string api_key;
    unsigned short port = 8080;
    std::size_t context = 4096;
    std::size_t gpu_memory_limit = 0;
    for (int i = 1; i < argc; ++i) {
        const std::wstring_view option(argv[i]);
        if (option == L"--help" || option == L"-h") { print_usage(); return 0; }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for server option");
        if (option == L"--model") model_path = std::filesystem::path(argv[++i]);
        else if (option == L"--host") host = utf8(argv[++i]);
        else if (option == L"--port") {
            const auto value = std::stoul(argv[++i]);
            if (value == 0 || value > 65535) throw std::invalid_argument("port must be in 1..65535");
            port = static_cast<unsigned short>(value);
        } else if (option == L"--context") context = std::stoull(argv[++i]);
        else if (option == L"--gpu-memory-limit-mib") gpu_memory_limit = memory_limit_bytes(argv[++i]);
        else if (option == L"--api-key") api_key = utf8(argv[++i]);
        else throw std::invalid_argument("unknown server option: " + utf8(argv[i]));
    }
    if (model_path.empty()) { print_usage(); return 2; }

    IN_ADDR address{};
    if (InetPtonA(AF_INET, host.c_str(), &address) != 1) throw std::invalid_argument("--host must be an IPv4 address");
    if (address.s_addr != htonl(INADDR_LOOPBACK) && api_key.empty())
        throw std::invalid_argument("--api-key is required when binding beyond 127.0.0.1");

    std::cout << "Loading model...\n";
    ynix_ai_engine::QwenRuntime runtime(model_path, context, gpu_memory_limit);
    const auto architecture = runtime.config().architecture;
    const auto served_model = model_path.stem().string();

    WSADATA data{};
    if (WSAStartup(MAKEWORD(2, 2), &data) != 0) throw std::runtime_error("Winsock initialization failed");
    struct WsaGuard { ~WsaGuard() { WSACleanup(); } } wsa_guard;
    SocketGuard listener{socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)};
    if (listener.value == INVALID_SOCKET) throw std::runtime_error("socket creation failed");
    BOOL reuse = TRUE;
    setsockopt(listener.value, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&reuse), sizeof(reuse));
    sockaddr_in endpoint{};
    endpoint.sin_family = AF_INET;
    endpoint.sin_addr = address;
    endpoint.sin_port = htons(port);
    if (bind(listener.value, reinterpret_cast<const sockaddr*>(&endpoint), sizeof(endpoint)) == SOCKET_ERROR)
        throw std::runtime_error("bind failed; port may already be in use");
    if (listen(listener.value, 16) == SOCKET_ERROR) throw std::runtime_error("listen failed");
    std::cout << "Serving " << architecture << " at http://" << host << ':' << port << "\n"
              << "API: /health, /api/tags, /v1/models, /v1/chat/completions, /v1/completions\n";

    for (;;) {
        SocketGuard client{accept(listener.value, nullptr, nullptr)};
        if (client.value == INVALID_SOCKET) continue;
        DWORD timeout = 300000;
        setsockopt(client.value, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout));
        try {
            const auto request = read_request(client.value);
            HttpResponse response;
            bool response_started = false;
            try { response = handle_request(request, runtime, api_key, served_model, client.value, response_started); }
            catch (const std::invalid_argument& error) { response = error_response(400, error.what()); }
            catch (const std::exception& error) { response = error_response(500, error.what()); }
            if (!response_started) send_response(client.value, response);
        } catch (const std::exception& error) {
            send_response(client.value, error_response(400, error.what()));
        }
    }
}

} // namespace

int wmain(int argc, wchar_t** argv) {
    SetConsoleOutputCP(CP_UTF8);
    try { return server_main(argc, argv); }
    catch (const std::exception& error) { std::cerr << "Server error: " << error.what() << '\n'; return 1; }
}
