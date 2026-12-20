#include "ynix_ai_engine/json.hpp"

#include <charconv>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ynix_ai_engine {
namespace {

void append_utf8(std::string& out, std::uint32_t cp) {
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
}

class Parser {
public:
    explicit Parser(std::string_view input) : input_(input) {}
    JsonValue parse() {
        auto value = parse_value(0);
        whitespace();
        if (position_ != input_.size()) fail("unexpected characters after JSON value");
        return value;
    }
private:
    std::string_view input_;
    std::size_t position_{};

    [[noreturn]] void fail(const char* reason) const {
        throw std::runtime_error(std::string("invalid JSON at byte ") + std::to_string(position_) + ": " + reason);
    }
    void whitespace() {
        while (position_ < input_.size() && (input_[position_] == ' ' || input_[position_] == '\t' ||
               input_[position_] == '\r' || input_[position_] == '\n')) ++position_;
    }
    bool consume(char c) {
        whitespace();
        if (position_ < input_.size() && input_[position_] == c) { ++position_; return true; }
        return false;
    }
    void expect(char c) { if (!consume(c)) fail("expected punctuation"); }
    std::uint32_t hex4() {
        if (position_ + 4 > input_.size()) fail("truncated unicode escape");
        std::uint32_t value = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = input_[position_++];
            value <<= 4;
            if (c >= '0' && c <= '9') value |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') value |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') value |= static_cast<std::uint32_t>(c - 'A' + 10);
            else fail("invalid unicode escape");
        }
        return value;
    }
    std::string parse_string() {
        whitespace();
        if (position_ >= input_.size() || input_[position_++] != '"') fail("expected string");
        std::string out;
        while (position_ < input_.size()) {
            const auto c = static_cast<unsigned char>(input_[position_++]);
            if (c == '"') return out;
            if (c < 0x20) fail("unescaped control character");
            if (c != '\\') { out.push_back(static_cast<char>(c)); continue; }
            if (position_ >= input_.size()) fail("truncated escape");
            switch (input_[position_++]) {
            case '"': out.push_back('"'); break; case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break; case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break; case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break; case 't': out.push_back('\t'); break;
            case 'u': {
                auto cp = hex4();
                if (cp >= 0xd800 && cp <= 0xdbff) {
                    if (position_ + 2 > input_.size() || input_[position_] != '\\' || input_[position_ + 1] != 'u') fail("missing low surrogate");
                    position_ += 2;
                    const auto low = hex4();
                    if (low < 0xdc00 || low > 0xdfff) fail("invalid low surrogate");
                    cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                } else if (cp >= 0xdc00 && cp <= 0xdfff) fail("unpaired low surrogate");
                append_utf8(out, cp);
                break;
            }
            default: fail("invalid escape");
            }
        }
        fail("unterminated string");
    }
    JsonValue parse_value(std::size_t depth) {
        if (depth > 64) fail("JSON nesting exceeds limit");
        whitespace();
        if (position_ >= input_.size()) fail("expected a JSON value");
        const char c = input_[position_];
        if (c == '"') return JsonValue{parse_string()};
        if (c == '{') {
            ++position_;
            JsonValue::Object object;
            if (consume('}')) return JsonValue{std::move(object)};
            do {
                auto key = parse_string();
                expect(':');
                object.insert_or_assign(std::move(key), parse_value(depth + 1));
            } while (consume(','));
            expect('}');
            return JsonValue{std::move(object)};
        }
        if (c == '[') {
            ++position_;
            JsonValue::Array array;
            if (consume(']')) return JsonValue{std::move(array)};
            do { array.push_back(parse_value(depth + 1)); } while (consume(','));
            expect(']');
            return JsonValue{std::move(array)};
        }
        if (input_.substr(position_, 4) == "true") { position_ += 4; return JsonValue{true}; }
        if (input_.substr(position_, 5) == "false") { position_ += 5; return JsonValue{false}; }
        if (input_.substr(position_, 4) == "null") { position_ += 4; return JsonValue{nullptr}; }
        const auto start = position_;
        while (position_ < input_.size() && std::string_view("-+0123456789.eE").find(input_[position_]) != std::string_view::npos) ++position_;
        if (start == position_) fail("invalid value");
        const auto number_text = input_.substr(start, position_ - start);
        const auto integer_start = number_text.front() == '-' ? std::size_t{1} : std::size_t{0};
        if (integer_start + 1 < number_text.size() && number_text[integer_start] == '0' &&
            number_text[integer_start + 1] >= '0' && number_text[integer_start + 1] <= '9')
            fail("leading zero in number");
        double number{};
        const auto result = std::from_chars(number_text.data(), number_text.data() + number_text.size(), number);
        if (result.ec != std::errc{} || result.ptr != number_text.data() + number_text.size() || !std::isfinite(number)) fail("invalid number");
        return JsonValue{number};
    }
};

void quote_json(std::string& out, std::string_view value) {
    static constexpr char hex[] = "0123456789abcdef";
    out.push_back('"');
    for (const auto raw : value) {
        const auto c = static_cast<unsigned char>(raw);
        switch (c) {
        case '"': out += "\\\""; break; case '\\': out += "\\\\"; break;
        case '\b': out += "\\b"; break; case '\f': out += "\\f"; break;
        case '\n': out += "\\n"; break; case '\r': out += "\\r"; break; case '\t': out += "\\t"; break;
        default:
            if (c < 0x20) { out += "\\u00"; out.push_back(hex[c >> 4]); out.push_back(hex[c & 0xf]); }
            else out.push_back(static_cast<char>(c));
        }
    }
    out.push_back('"');
}

void serialize(std::string& out, const JsonValue& value) {
    std::visit([&](const auto& item) {
        using T = std::decay_t<decltype(item)>;
        if constexpr (std::is_same_v<T, std::nullptr_t>) out += "null";
        else if constexpr (std::is_same_v<T, bool>) out += item ? "true" : "false";
        else if constexpr (std::is_same_v<T, double>) {
            char buffer[64];
            const auto result = std::to_chars(buffer, buffer + sizeof(buffer), item);
            if (result.ec != std::errc{}) throw std::runtime_error("failed to serialize JSON number");
            out.append(buffer, result.ptr);
        } else if constexpr (std::is_same_v<T, std::string>) quote_json(out, item);
        else if constexpr (std::is_same_v<T, JsonValue::Array>) {
            out.push_back('[');
            for (std::size_t i = 0; i < item.size(); ++i) { if (i) out.push_back(','); serialize(out, item[i]); }
            out.push_back(']');
        } else {
            out.push_back('{');
            bool first = true;
            for (const auto& [key, entry] : item) {
                if (!first) out.push_back(',');
                first = false;
                quote_json(out, key); out.push_back(':'); serialize(out, entry);
            }
            out.push_back('}');
        }
    }, value.value);
}

} // namespace

const JsonValue* JsonValue::find(std::string_view key) const {
    const auto* values = object();
    if (!values) return nullptr;
    const auto found = values->find(std::string(key));
    return found == values->end() ? nullptr : &found->second;
}
const std::string* JsonValue::string() const { return std::get_if<std::string>(&value); }
const double* JsonValue::number() const { return std::get_if<double>(&value); }
const bool* JsonValue::boolean() const { return std::get_if<bool>(&value); }
const JsonValue::Array* JsonValue::array() const { return std::get_if<Array>(&value); }
const JsonValue::Object* JsonValue::object() const { return std::get_if<Object>(&value); }

JsonValue parse_json(std::string_view input) { return Parser(input).parse(); }
std::string serialize_json(const JsonValue& value) { std::string out; serialize(out, value); return out; }

} // namespace ynix_ai_engine
