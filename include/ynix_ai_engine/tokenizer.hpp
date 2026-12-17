#pragma once

#include "ynix_ai_engine/gguf.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ynix_ai_engine {

class GgufTokenizer {
public:
    explicit GgufTokenizer(const GgufInfo& model);
    std::vector<std::uint32_t> encode(std::string_view text) const;
    std::string decode(const std::vector<std::uint32_t>& ids) const;
    std::size_t vocabulary_size() const noexcept { return tokens_.size(); }
    std::int64_t bos_token_id() const noexcept { return bos_id_; }
    std::int64_t eos_token_id() const noexcept { return eos_id_; }

private:
    std::vector<std::string> tokens_;
    std::vector<bool> special_;
    std::unordered_map<std::string, std::uint32_t> token_ids_;
    std::unordered_map<std::string, std::uint32_t> merge_ranks_;
    std::vector<std::string> special_tokens_by_length_;
    std::int64_t bos_id_{-1};
    std::int64_t eos_id_{-1};
    bool qwen2_pretokenizer_{};

    std::vector<std::uint32_t> encode_plain(std::string_view text) const;
};

} // namespace ynix_ai_engine
