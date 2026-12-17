#pragma once

#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ynix_ai_engine {

struct JsonValue {
    using Array = std::vector<JsonValue>;
    using Object = std::unordered_map<std::string, JsonValue>;
    using Storage = std::variant<std::nullptr_t, bool, double, std::string, Array, Object>;
    Storage value{nullptr};

    const JsonValue* find(std::string_view key) const;
    const std::string* string() const;
    const double* number() const;
    const bool* boolean() const;
    const Array* array() const;
    const Object* object() const;
};

JsonValue parse_json(std::string_view input);
std::string serialize_json(const JsonValue& value);

} // namespace ynix_ai_engine
