#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ynix_ai_engine::detail {

void validate_generation_options(const GenerationOptions& options) {
    if (!std::isfinite(options.temperature) || options.temperature < 0.0f)
        throw std::invalid_argument("temperature precisa ser finita e nao negativa");
    if (!std::isfinite(options.top_p) || !(options.top_p > 0.0f && options.top_p <= 1.0f))
        throw std::invalid_argument("top_p precisa estar em (0, 1]");
}

std::uint32_t choose_token(std::span<const float> logits, const GenerationOptions& options,
                           std::mt19937_64& random) {
    if (logits.empty()) throw std::runtime_error("modelo retornou logits vazios");
    validate_generation_options(options);
    for (const auto value : logits)
        if (!std::isfinite(value)) throw std::runtime_error("modelo retornou logits nao finitos");

    if (options.temperature == 0.0f || options.top_k == 1)
        return static_cast<std::uint32_t>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));

    std::vector<std::size_t> indices(logits.size());
    for (std::size_t i = 0; i < indices.size(); ++i) indices[i] = i;
    const auto keep = options.top_k == 0 ? indices.size() : std::min(options.top_k, indices.size());
    std::partial_sort(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(keep), indices.end(),
        [&](std::size_t a, std::size_t b) { return logits[a] > logits[b]; });
    indices.resize(keep);

    const double inverse_temperature = 1.0 / static_cast<double>(options.temperature);
    const double max_value = static_cast<double>(logits[indices.front()]) * inverse_temperature;
    std::vector<double> probabilities;
    probabilities.reserve(indices.size());
    double total = 0.0;
    for (const auto index : indices) {
        const double weight = std::exp(static_cast<double>(logits[index]) * inverse_temperature - max_value);
        probabilities.push_back(weight);
        total += weight;
    }
    if (!(total > 0.0) || !std::isfinite(total))
        throw std::runtime_error("distribuicao de amostragem invalida");
    for (auto& probability : probabilities) probability /= total;

    if (options.top_p < 1.0f) {
        double cumulative = 0.0;
        std::size_t count = 0;
        do { cumulative += probabilities[count++]; } while (count < probabilities.size() && cumulative < options.top_p);
        indices.resize(count);
        probabilities.resize(count);
        const double retained = std::accumulate(probabilities.begin(), probabilities.end(), 0.0);
        for (auto& probability : probabilities) probability /= retained;
    }
    std::discrete_distribution<std::size_t> distribution(probabilities.begin(), probabilities.end());
    return static_cast<std::uint32_t>(indices[distribution(random)]);
}

} // namespace ynix_ai_engine::detail
