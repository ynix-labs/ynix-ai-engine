#include "ynix_ai_engine/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ynix_ai_engine {
namespace {

using ByteMap = std::array<std::uint32_t, 256>;

ByteMap make_byte_map() {
    ByteMap map{};
    std::uint32_t extra = 0;
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) || (byte >= 174 && byte <= 255);
        map[byte] = visible ? byte : 256 + extra++;
    }
    return map;
}

const ByteMap& byte_map() { static const auto map = make_byte_map(); return map; }

std::string encode_codepoint(std::uint32_t cp) {
    std::string out;
    if (cp <= 0x7f) out.push_back(static_cast<char>(cp));
    else if (cp <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else if (cp <= 0xffff) {
        out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xf0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
    }
    return out;
}

std::uint32_t read_codepoint(std::string_view text, std::size_t& position) {
    const auto lead = static_cast<unsigned char>(text[position++]);
    if (lead < 0x80) return lead;
    int continuation = lead >= 0xf0 ? 3 : (lead >= 0xe0 ? 2 : 1);
    std::uint32_t cp = lead & (continuation == 3 ? 0x07u : continuation == 2 ? 0x0fu : 0x1fu);
    for (int i = 0; i < continuation && position < text.size(); ++i)
        cp = (cp << 6) | (static_cast<unsigned char>(text[position++]) & 0x3fu);
    return cp;
}

std::string merge_key(std::string_view left, std::string_view right) {
    std::string key(left);
    key.push_back('\0');
    key.append(right);
    return key;
}

bool is_space(std::uint32_t cp) {
    return cp == 0x20 || (cp >= 0x09 && cp <= 0x0d) || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

int category(std::uint32_t cp) {
    if (is_space(cp)) return 0;
    if (cp >= '0' && cp <= '9') return 2;
    if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z') || cp == '_' ||
        (cp >= 0x80 && !(cp >= 0x2000 && cp <= 0x2fff) && !(cp >= 0x1f000 && cp <= 0x1faff))) return 1;
    return 3;
}

std::vector<std::string_view> split_pretokens(std::string_view text, bool qwen2) {
    struct Rune { std::size_t begin; std::size_t end; std::uint32_t cp; int kind; };
    std::vector<Rune> runes;
    for (std::size_t pos = 0; pos < text.size();) {
        const auto begin = pos;
        const auto cp = read_codepoint(text, pos);
        runes.push_back({begin, pos, cp, category(cp)});
    }
    std::vector<std::string_view> pieces;
    for (std::size_t i = 0; i < runes.size();) {
        const auto start = i;
        bool contraction = false;
        if (runes[i].cp == '\'') {
            static constexpr std::array<std::string_view, 7> suffixes{"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"};
            for (const auto suffix : suffixes) {
                if (i + suffix.size() > runes.size()) continue;
                bool matches = true;
                for (std::size_t j = 0; j < suffix.size(); ++j) {
                    auto cp = runes[i + j].cp;
                    if (cp >= 'A' && cp <= 'Z') cp += 'a' - 'A';
                    if (cp != static_cast<unsigned char>(suffix[j])) { matches = false; break; }
                }
                if (matches) {
                    i += suffix.size();
                    pieces.push_back(text.substr(runes[start].begin, runes[i - 1].end - runes[start].begin));
                    contraction = true;
                    break;
                }
            }
        }
        if (contraction) continue;

        if (qwen2) {
            const auto is_line_break = [](std::uint32_t cp) { return cp == '\r' || cp == '\n'; };

            // Qwen2 allows one non-letter/non-number prefix before a letter run.
            // This is why inputs such as "/b" and "(a" must stay together.
            auto letter_start = i;
            if (runes[letter_start].kind != 1 && !is_line_break(runes[letter_start].cp) &&
                letter_start + 1 < runes.size() && runes[letter_start + 1].kind == 1)
                ++letter_start;
            if (letter_start < runes.size() && runes[letter_start].kind == 1) {
                i = letter_start + 1;
                while (i < runes.size() && runes[i].kind == 1) ++i;
                pieces.push_back(text.substr(runes[start].begin, runes[i - 1].end - runes[start].begin));
                continue;
            }

            // The Qwen2 pre-tokenizer isolates every Unicode number rune.
            if (runes[i].kind == 2) {
                ++i;
                pieces.push_back(text.substr(runes[start].begin, runes[start].end - runes[start].begin));
                continue;
            }

            // Punctuation may absorb one leading ASCII space and trailing CR/LF.
            auto punctuation_start = i;
            if (runes[punctuation_start].cp == ' ') ++punctuation_start;
            if (punctuation_start < runes.size() && runes[punctuation_start].kind == 3) {
                i = punctuation_start + 1;
                while (i < runes.size() && runes[i].kind == 3) ++i;
                while (i < runes.size() && is_line_break(runes[i].cp)) ++i;
                pieces.push_back(text.substr(runes[start].begin, runes[i - 1].end - runes[start].begin));
                continue;
            }

            if (runes[i].kind == 0) {
                auto end = i;
                while (end < runes.size() && runes[end].kind == 0) ++end;
                auto last_line_break = i;
                for (auto cursor = i; cursor < end; ++cursor)
                    if (is_line_break(runes[cursor].cp)) last_line_break = cursor;
                if (last_line_break != i || is_line_break(runes[i].cp)) {
                    i = last_line_break + 1;
                    while (i < end && is_line_break(runes[i].cp)) ++i;
                } else if (end == runes.size()) {
                    i = end;
                } else if (end - i > 1) {
                    i = end - 1;
                } else if (i + 1 < runes.size() && runes[i].cp == ' ' &&
                           runes[i + 1].kind == 3) {
                    // The punctuation alternative will consume this single space.
                    auto punct = i + 1;
                    while (punct < runes.size() && runes[punct].kind == 3) ++punct;
                    while (punct < runes.size() && is_line_break(runes[punct].cp)) ++punct;
                    pieces.push_back(text.substr(runes[start].begin, runes[punct - 1].end - runes[start].begin));
                    i = punct;
                    continue;
                } else if (i + 1 < runes.size() && runes[i + 1].kind == 1 && !is_line_break(runes[i].cp)) {
                    // Leave a single prefix rune for the Qwen2 letter alternative above.
                    ++i;
                } else {
                    i = end;
                }
                pieces.push_back(text.substr(runes[start].begin, runes[i - 1].end - runes[start].begin));
                continue;
            }
        }

        if (runes[i].kind == 0) {
            ++i;
            while (i < runes.size() && runes[i].kind == 0) ++i;
            if (i - start == 1 && runes[start].cp == 0x20 && i < runes.size()) {
                const auto kind = runes[i].kind;
                ++i;
                if (kind != 3) while (i < runes.size() && runes[i].kind == kind) ++i;
                else while (i < runes.size() && runes[i].kind == 3) ++i;
            }
        } else {
            const auto kind = runes[i].kind;
            ++i;
            if (kind == 2) {
                while (i < runes.size() && runes[i].kind == kind && i - start < 3) ++i;
            } else {
                while (i < runes.size() && runes[i].kind == kind) ++i;
            }
        }
        pieces.push_back(text.substr(runes[start].begin, runes[i - 1].end - runes[start].begin));
    }
    return pieces;
}

std::int64_t read_special_id(const GgufInfo& model, const char* key) {
    const auto* value = model.find_metadata(key);
    if (const auto* id = value ? std::get_if<std::uint64_t>(value) : nullptr)
        return *id <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ? static_cast<std::int64_t>(*id) : -1;
    if (const auto* id = value ? std::get_if<std::int64_t>(value) : nullptr) return *id;
    return -1;
}

} // namespace

GgufTokenizer::GgufTokenizer(const GgufInfo& model) {
    const auto* tokens_value = model.find_metadata("tokenizer.ggml.tokens");
    const auto* token_array = tokens_value ? std::get_if<std::vector<std::string>>(tokens_value) : nullptr;
    if (!token_array || token_array->empty()) throw std::runtime_error("GGUF sem tokenizer.ggml.tokens");
    tokens_ = *token_array;
    const auto* pre_value = model.find_metadata("tokenizer.ggml.pre");
    const auto* pre = pre_value ? std::get_if<std::string>(pre_value) : nullptr;
    qwen2_pretokenizer_ = pre && (*pre == "qwen2" || *pre == "qwen35");
    token_ids_.reserve(tokens_.size());
    special_.assign(tokens_.size(), false);

    const auto* types_value = model.find_metadata("tokenizer.ggml.token_type");
    const auto* token_types = types_value ? std::get_if<std::vector<std::uint64_t>>(types_value) : nullptr;
    const auto* signed_token_types = types_value ? std::get_if<std::vector<std::int64_t>>(types_value) : nullptr;
    for (std::size_t i = 0; i < tokens_.size(); ++i) {
        token_ids_.emplace(tokens_[i], static_cast<std::uint32_t>(i));
        const auto type = token_types && i < token_types->size() ? (*token_types)[i]
            : signed_token_types && i < signed_token_types->size() && (*signed_token_types)[i] >= 0
                ? static_cast<std::uint64_t>((*signed_token_types)[i]) : 1;
        special_[i] = type == 3 || type == 4;
        if (special_[i]) special_tokens_by_length_.push_back(tokens_[i]);
    }
    std::sort(special_tokens_by_length_.begin(), special_tokens_by_length_.end(),
              [](const auto& a, const auto& b) { return a.size() > b.size(); });

    const auto* merges_value = model.find_metadata("tokenizer.ggml.merges");
    const auto* merges = merges_value ? std::get_if<std::vector<std::string>>(merges_value) : nullptr;
    if (!merges) throw std::runtime_error("GGUF sem tokenizer.ggml.merges para BPE");
    merge_ranks_.reserve(merges->size());
    for (std::size_t rank = 0; rank < merges->size(); ++rank) {
        const auto& merge = (*merges)[rank];
        const auto separator = merge.find(' ');
        if (separator != std::string::npos)
            merge_ranks_.emplace(merge_key(std::string_view(merge).substr(0, separator),
                                           std::string_view(merge).substr(separator + 1)),
                                 static_cast<std::uint32_t>(rank));
    }
    bos_id_ = read_special_id(model, "tokenizer.ggml.bos_token_id");
    eos_id_ = read_special_id(model, "tokenizer.ggml.eos_token_id");
}

std::vector<std::uint32_t> GgufTokenizer::encode_plain(std::string_view text) const {
    std::vector<std::uint32_t> output;
    const auto& map = byte_map();
    for (const auto piece : split_pretokens(text, qwen2_pretokenizer_)) {
        std::vector<std::string> symbols;
        symbols.reserve(piece.size());
        for (const unsigned char byte : piece) symbols.push_back(encode_codepoint(map[byte]));

        while (symbols.size() > 1) {
            std::size_t best = symbols.size();
            std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
            for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                const auto found = merge_ranks_.find(merge_key(symbols[i], symbols[i + 1]));
                if (found != merge_ranks_.end() && found->second < best_rank) {
                    best = i;
                    best_rank = found->second;
                }
            }
            if (best == symbols.size()) break;
            symbols[best] += symbols[best + 1];
            symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(best + 1));
        }
        for (const auto& symbol : symbols) {
            const auto found = token_ids_.find(symbol);
            if (found == token_ids_.end()) throw std::runtime_error("token BPE ausente no vocabulario GGUF");
            output.push_back(found->second);
        }
    }
    return output;
}

std::vector<std::uint32_t> GgufTokenizer::encode(std::string_view text) const {
    std::vector<std::uint32_t> output;
    std::size_t cursor = 0;
    while (cursor < text.size()) {
        std::size_t match_pos = std::string_view::npos;
        std::size_t match_len = 0;
        std::uint32_t match_id = 0;
        for (std::size_t pos = cursor; pos < text.size(); ++pos) {
            for (const auto& token : special_tokens_by_length_) {
                if (token.size() > match_len && pos + token.size() <= text.size() && text.substr(pos, token.size()) == token) {
                    const auto found = token_ids_.find(token);
                    if (found != token_ids_.end()) { match_pos = pos; match_len = token.size(); match_id = found->second; }
                }
            }
            if (match_pos == pos) break;
        }
        if (match_pos == std::string_view::npos) {
            auto plain = encode_plain(text.substr(cursor));
            output.insert(output.end(), plain.begin(), plain.end());
            break;
        }
        if (match_pos > cursor) {
            auto plain = encode_plain(text.substr(cursor, match_pos - cursor));
            output.insert(output.end(), plain.begin(), plain.end());
        }
        output.push_back(match_id);
        cursor = match_pos + match_len;
    }
    return output;
}

std::string GgufTokenizer::decode(const std::vector<std::uint32_t>& ids) const {
    std::array<std::int32_t, 2048> reverse{};
    reverse.fill(-1);
    const auto& map = byte_map();
    for (std::size_t byte = 0; byte < map.size(); ++byte) reverse[map[byte]] = static_cast<std::int32_t>(byte);
    std::string output;
    for (const auto id : ids) {
        if (id >= tokens_.size()) throw std::out_of_range("token ID fora do vocabulario GGUF");
        if (special_[id]) { output += tokens_[id]; continue; }
        const auto& token = tokens_[id];
        for (std::size_t pos = 0; pos < token.size();) {
            const auto cp = read_codepoint(token, pos);
            if (cp >= reverse.size() || reverse[cp] < 0) throw std::runtime_error("token contem byte BPE invalido");
            output.push_back(static_cast<char>(reverse[cp]));
        }
    }
    return output;
}

} // namespace ynix_ai_engine
