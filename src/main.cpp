#include "ynix_ai_engine/gguf.hpp"
#include "ynix_ai_engine/model.hpp"

#include "ynix_ai_engine/tokenizer.hpp"

#include "ynix_ai_engine/runtime.hpp"

#include <algorithm>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {
void usage() {
    std::cout << "Ynix AI Engine 0.2\n"
              << "Uso:\n"
              << "  \"Ynix AI Engine\" inspect <modelo.gguf> [--tensors|--validate]\n"
              << "  \"Ynix AI Engine\" tokenize <modelo.gguf> <texto>\n"
              << "  \"Ynix AI Engine\" generate <modelo.gguf> <prompt> [max_tokens]\n";
}
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::string(argv[1]) == "generate") {
        try {
            const std::size_t max_tokens = argc >= 5 ? std::stoull(argv[4]) : 32;
            ynix_ai_engine::QwenRuntime runtime{std::filesystem::path(argv[2]), 4096};
            const std::string chat_prompt = "<|im_start|>user\n" + std::string(argv[3]) +
                                            "<|im_end|>\n<|im_start|>assistant\n";
            const auto prompt_ids = runtime.tokenizer().encode(chat_prompt);
            if (prompt_ids.empty()) throw std::runtime_error("prompt nao gerou tokens");
            if (prompt_ids.size() + max_tokens > runtime.config().context_length)
                throw std::runtime_error("prompt e geracao excedem contexto configurado");

            std::vector<float> logits;
            for (std::size_t position = 0; position < prompt_ids.size(); ++position)
                logits = runtime.forward_token(prompt_ids[position], position);
            auto position = prompt_ids.size();
            for (std::size_t generated = 0; generated < max_tokens; ++generated) {
                const auto best = static_cast<std::uint32_t>(std::distance(logits.begin(),
                    std::max_element(logits.begin(), logits.end())));
                if (best == runtime.tokenizer().eos_token_id()) break;
                std::cout << runtime.tokenizer().decode({best}) << std::flush;
                ++position;
                if (generated + 1 < max_tokens) logits = runtime.forward_token(best, position - 1);
            }
            std::cout << '\n';
        } catch (const std::exception& error) {
            std::cerr << "Erro: " << error.what() << '\n';
            return 1;
        }
        return 0;
    }
    if (argc >= 4 && std::string(argv[1]) == "tokenize") {
        try {
            const auto info = ynix_ai_engine::read_gguf(std::filesystem::path(argv[2]));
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
    if (argc < 3 || std::string(argv[1]) != "inspect") { usage(); return 2; }
    const bool show_tensors = argc > 3 && std::string(argv[3]) == "--tensors";
    const bool validate = argc > 3 && std::string(argv[3]) == "--validate";
    try {
        const auto info = ynix_ai_engine::read_gguf(std::filesystem::path(argv[2]));
        std::cout << "GGUF v" << info.version << " | " << info.file_size << " bytes | "
                  << info.tensors.size() << " tensors\n";
        for (const auto& [key, value] : info.metadata) {
            if (key.rfind("general.", 0) == 0 || key.find(".block_count") != std::string::npos ||
                key.find(".embedding_length") != std::string::npos || key.find(".context_length") != std::string::npos ||
                key.find(".head_count") != std::string::npos || key.find("tokenizer.ggml.model") == 0) {
                std::cout << key << " = " << ynix_ai_engine::metadata_to_string(value) << '\n';
            }
        }
        std::cout << "Dados dos tensores: offset " << info.data_offset << " (alinhamento GGUF)\n";
        if (validate) {
            const ynix_ai_engine::MappedGguf model{std::filesystem::path(argv[2])};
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
