#include "ynix_ai_engine/cpu.hpp"
#include "ynix_ai_engine/quant.hpp"

#include <array>
#include <limits>
#include <stdexcept>

namespace ynix_ai_engine {

std::vector<float> cpu_matvec(const TensorInfo& tensor,
                              std::span<const std::byte> weights,
                              std::span<const float> input) {
    if (tensor.dimensions.size() < 2)
        throw std::invalid_argument("matvec exige tensor com dimensoes [K, M]: " + tensor.name);
    const auto width = tensor.dimensions[0];
    std::uint64_t rows = 1;
    for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
        const auto dimension = tensor.dimensions[i];
        if (dimension != 0 && rows > std::numeric_limits<std::uint64_t>::max() / dimension)
            throw std::invalid_argument("dimensoes de saida excedem limite: " + tensor.name);
        rows *= dimension;
    }
    if (width != input.size())
        throw std::invalid_argument("tamanho do vetor nao corresponde a dimensao K: " + tensor.name);
    if (width % 256 != 0)
        throw std::invalid_argument("K precisa ser multiplo de 256 para Q4_K/Q6_K: " + tensor.name);
    if (tensor.type != 12 && tensor.type != 14)
        throw std::invalid_argument("matvec CPU ainda suporta somente Q4_K e Q6_K; recebido " + tensor_type_name(tensor.type));

    const auto block_bytes = tensor.type == 12 ? std::size_t{144} : std::size_t{210};
    const auto blocks_per_row = static_cast<std::size_t>(width / 256);
    if (rows > static_cast<std::uint64_t>(weights.size()) / (blocks_per_row * block_bytes))
        throw std::invalid_argument("buffer de pesos menor que o tensor: " + tensor.name);

    std::vector<float> output(static_cast<std::size_t>(rows), 0.0f);
    std::array<float, 256> decoded{};
    for (std::size_t row = 0; row < output.size(); ++row) {
        float sum = 0.0f;
        const auto row_offset = row * blocks_per_row * block_bytes;
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const auto offset = row_offset + block * block_bytes;
            const auto quant_block = weights.subspan(offset, block_bytes);
            if (tensor.type == 12)
                dequantize_q4_k(quant_block, decoded);
            else
                dequantize_q6_k(quant_block, decoded);

            const auto input_offset = block * 256;
            for (std::size_t i = 0; i < 256; ++i)
                sum += decoded[i] * input[input_offset + i];
        }
        output[row] = sum;
    }
    return output;
}

} // namespace ynix_ai_engine
