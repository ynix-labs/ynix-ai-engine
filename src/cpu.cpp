#include "ynix_ai_engine/cpu.hpp"
#include "ynix_ai_engine/quant.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

namespace ynix_ai_engine {
namespace {

class CpuExecutor {
public:
    CpuExecutor() {
        SYSTEM_INFO system_info{};
        GetSystemInfo(&system_info);
        const auto hardware = system_info.dwNumberOfProcessors != 0
            ? system_info.dwNumberOfProcessors : std::thread::hardware_concurrency();
        const auto count = std::clamp<std::size_t>(hardware == 0 ? 1 : hardware, 1, 16);
        workers_.reserve(count);
        for (std::size_t i = 0; i < count; ++i) workers_.emplace_back([this] { worker_loop(); });
    }

    std::size_t worker_count() const noexcept { return workers_.size(); }

    ~CpuExecutor() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
            ++generation_;
        }
        work_ready_.notify_all();
        for (auto& worker : workers_) worker.join();
    }

    void parallel_for(std::size_t count, std::function<void(std::size_t)> job) {
        if (count < 128 || workers_.size() < 2) {
            for (std::size_t i = 0; i < count; ++i) job(i);
            return;
        }
        std::unique_lock lock(mutex_);
        job_ = std::move(job);
        count_ = count;
        next_.store(0, std::memory_order_relaxed);
        remaining_ = workers_.size();
        ++generation_;
        work_ready_.notify_all();
        finished_.wait(lock, [this] { return remaining_ == 0; });
        job_ = {};
    }

private:
    std::vector<std::thread> workers_;
    std::mutex mutex_;
    std::condition_variable work_ready_;
    std::condition_variable finished_;
    std::function<void(std::size_t)> job_;
    std::atomic_size_t next_{};
    std::size_t count_{};
    std::size_t remaining_{};
    std::size_t generation_{};
    bool stopping_{};

    void worker_loop() {
        std::size_t seen_generation = 0;
        std::unique_lock lock(mutex_);
        for (;;) {
            work_ready_.wait(lock, [this, seen_generation] {
                return stopping_ || generation_ != seen_generation;
            });
            if (stopping_) return;
            seen_generation = generation_;
            lock.unlock();
            for (;;) {
                const auto row = next_.fetch_add(1, std::memory_order_relaxed);
                if (row >= count_) break;
                job_(row);
            }
            lock.lock();
            if (--remaining_ == 0) finished_.notify_one();
        }
    }
};

CpuExecutor& cpu_executor() {
    static CpuExecutor executor;
    return executor;
}

std::uint32_t read_u32(std::span<const std::byte> data, std::size_t offset) {
    return std::to_integer<std::uint32_t>(data[offset]) |
           (std::to_integer<std::uint32_t>(data[offset + 1]) << 8) |
           (std::to_integer<std::uint32_t>(data[offset + 2]) << 16) |
           (std::to_integer<std::uint32_t>(data[offset + 3]) << 24);
}

float half_to_float(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    std::uint32_t exponent = (bits >> 10) & 0x1fu;
    std::uint32_t mantissa = bits & 0x3ffu;
    std::uint32_t value{};
    if (exponent == 0) {
        if (mantissa == 0) value = sign;
        else {
            int shift = 0;
            while ((mantissa & 0x400u) == 0) { mantissa <<= 1; ++shift; }
            mantissa &= 0x3ffu;
            value = sign | (static_cast<std::uint32_t>(127 - 14 - shift) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1f) value = sign | 0x7f800000u | (mantissa << 13);
    else value = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    return std::bit_cast<float>(value);
}

float bfloat16_to_float(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

struct Q8KBlock {
    float d{};
    std::array<std::int8_t, 256> values{};
    std::array<std::int16_t, 16> sums{};
};

Q8KBlock quantize_q8_k(std::span<const float, 256> input) {
    Q8KBlock block;
    float maximum = 0.0f;
    float signed_maximum = 0.0f;
    for (const auto value : input) {
        const float magnitude = std::abs(value);
        if (magnitude > maximum) { maximum = magnitude; signed_maximum = value; }
    }
    if (maximum == 0.0f) return block;
    const float inverse_scale = -127.0f / signed_maximum;
    block.d = 1.0f / inverse_scale;
    for (std::size_t i = 0; i < 256; ++i) {
        const auto quantized = static_cast<int>(std::nearbyint(inverse_scale * input[i]));
        block.values[i] = static_cast<std::int8_t>(std::min(127, quantized));
        block.sums[i / 16] += block.values[i];
    }
    return block;
}

void q4_k_scales(const std::byte* packed, std::array<std::uint8_t, 8>& scales,
                 std::array<std::uint8_t, 8>& minima) {
    for (int i = 0; i < 8; ++i) {
        const auto byte = [](const std::byte* p) { return std::to_integer<std::uint8_t>(*p); };
        if (i < 4) {
            scales[i] = byte(packed + i) & 0x3f;
            minima[i] = byte(packed + i + 4) & 0x3f;
        } else {
            scales[i] = (byte(packed + i + 4) & 0x0f) | ((byte(packed + i - 4) >> 6) << 4);
            minima[i] = (byte(packed + i + 4) >> 4) | ((byte(packed + i) >> 6) << 4);
        }
    }
}

float dot_q4_k_q8_k(std::span<const std::byte, 144> weight,
                    const Q8KBlock& input) {
    const float d = half_to_float(static_cast<std::uint16_t>(
        std::to_integer<std::uint8_t>(weight[0]) |
        (std::to_integer<std::uint8_t>(weight[1]) << 8)));
    const float dmin = half_to_float(static_cast<std::uint16_t>(
        std::to_integer<std::uint8_t>(weight[2]) |
        (std::to_integer<std::uint8_t>(weight[3]) << 8)));
    std::array<std::uint8_t, 8> scales{}, minima{};
    q4_k_scales(weight.data() + 4, scales, minima);
    const auto* quants = weight.data() + 16;
    float scale_sums[8]{};
    float minimum_sum = 0.0f;
    for (int group = 0; group < 8; ++group) {
        int dot = 0;
        int input_sum = 0;
        const int base = group * 32;
        const int packed_base = (group / 2) * 32;
        for (int i = 0; i < 32; ++i) {
            const auto packed = std::to_integer<std::uint8_t>(quants[packed_base + i]);
            const int q4 = (group & 1) ? (packed >> 4) : (packed & 0x0f);
            const int q8 = input.values[base + i];
            dot += q4 * q8;
            input_sum += q8;
        }
        scale_sums[group] = (d * input.d) * static_cast<float>(scales[group] * dot);
        minimum_sum -= (dmin * input.d) * static_cast<float>(minima[group] * input_sum);
    }
    float result = minimum_sum;
    for (const auto sum : scale_sums) result += sum;
    return result;
}

} // namespace

std::size_t cpu_worker_count() { return cpu_executor().worker_count(); }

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
    std::size_t bytes_per_row{};
    std::size_t blocks_per_row{};
    std::size_t block_bytes{};
    if (tensor.type == 12 || tensor.type == 13 || tensor.type == 14) {
        if (width % 256 != 0)
            throw std::invalid_argument("K precisa ser multiplo de 256 para Q4_K/Q5_K/Q6_K: " + tensor.name);
        block_bytes = tensor.type == 12 ? 144 : tensor.type == 13 ? 176 : 210;
        blocks_per_row = static_cast<std::size_t>(width / 256);
        bytes_per_row = blocks_per_row * block_bytes;
    } else if (tensor.type == 8) {
        if (width % 32 != 0) throw std::invalid_argument("K precisa ser multiplo de 32 para Q8_0: " + tensor.name);
        block_bytes = 34;
        blocks_per_row = static_cast<std::size_t>(width / 32);
        bytes_per_row = blocks_per_row * block_bytes;
    } else if (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) {
        const auto scalar_bytes = tensor.type == 0 ? std::size_t{4} : std::size_t{2};
        if (width > std::numeric_limits<std::size_t>::max() / scalar_bytes)
            throw std::invalid_argument("linha de tensor excede limite: " + tensor.name);
        bytes_per_row = static_cast<std::size_t>(width) * scalar_bytes;
    } else {
        throw std::invalid_argument("matvec CPU ainda nao suporta o tipo " + tensor_type_name(tensor.type));
    }
    if (bytes_per_row != 0 && rows > static_cast<std::uint64_t>(weights.size() / bytes_per_row))
        throw std::invalid_argument("buffer de pesos menor que o tensor: " + tensor.name);

    std::vector<Q8KBlock> q8k_input;
    if (tensor.type == 12) {
        q8k_input.resize(blocks_per_row);
        for (std::size_t block = 0; block < blocks_per_row; ++block) {
            const auto input_block = std::span<const float, 256>(input.data() + block * 256, 256);
            q8k_input[block] = quantize_q8_k(input_block);
        }
    }
    std::vector<float> output(static_cast<std::size_t>(rows), 0.0f);
    cpu_executor().parallel_for(output.size(), [&](std::size_t row) {
        float sum = 0.0f;
        const auto row_offset = row * bytes_per_row;
        if (tensor.type == 12 || tensor.type == 13 || tensor.type == 14) {
            std::array<float, 256> decoded{};
            for (std::size_t block = 0; block < blocks_per_row; ++block) {
                const auto offset = row_offset + block * block_bytes;
                const auto quant_block = weights.subspan(offset, block_bytes);
                if (tensor.type == 12) {
                    const auto fixed_block = std::span<const std::byte, 144>(quant_block.data(), 144);
                    sum += dot_q4_k_q8_k(fixed_block, q8k_input[block]);
                    continue;
                } else if (tensor.type == 13) dequantize_q5_k(quant_block, decoded);
                else dequantize_q6_k(quant_block, decoded);
                const auto input_offset = block * 256;
                for (std::size_t i = 0; i < 256; ++i) sum += decoded[i] * input[input_offset + i];
            }
        } else if (tensor.type == 8) {
            std::array<float, 32> decoded{};
            for (std::size_t block = 0; block < blocks_per_row; ++block) {
                dequantize_q8_0(weights.subspan(row_offset + block * block_bytes, block_bytes), decoded);
                const auto input_offset = block * 32;
                for (std::size_t i = 0; i < 32; ++i) sum += decoded[i] * input[input_offset + i];
            }
        } else if (tensor.type == 0) {
            for (std::size_t i = 0; i < input.size(); ++i)
                sum += std::bit_cast<float>(read_u32(weights, row_offset + i * 4)) * input[i];
        } else {
            for (std::size_t i = 0; i < input.size(); ++i) {
                const auto offset = row_offset + i * 2;
                const auto bits = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(weights[offset])) |
                                  static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(weights[offset + 1]) << 8);
                sum += (tensor.type == 30 ? bfloat16_to_float(bits) : half_to_float(bits)) * input[i];
            }
        }
        output[row] = sum;
    });
    return output;
}

std::vector<float> cpu_embedding(const TensorInfo& tensor,
                                 std::span<const std::byte> weights,
                                 std::uint32_t token_id) {
    if (tensor.dimensions.size() < 2)
        throw std::invalid_argument("embedding exige tensor com dimensoes [hidden, vocab]: " + tensor.name);
    const auto width = static_cast<std::size_t>(tensor.dimensions[0]);
    const auto vocabulary = tensor.dimensions[1];
    if (width == 0) throw std::invalid_argument("embedding tem largura zero: " + tensor.name);
    if (token_id >= vocabulary) throw std::out_of_range("token ID excede vocabulario do embedding");

    std::size_t row_bytes{};
    if (tensor.type == 12 || tensor.type == 13 || tensor.type == 14) {
        if (width % 256 != 0) throw std::invalid_argument("embedding quantizado exige hidden multiplo de 256");
        row_bytes = (width / 256) * (tensor.type == 12 ? 144 : tensor.type == 13 ? 176 : 210);
    } else if (tensor.type == 8) {
        if (width % 32 != 0) throw std::invalid_argument("embedding Q8_0 exige hidden multiplo de 32");
        row_bytes = (width / 32) * 34;
    } else if (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) {
        row_bytes = width * (tensor.type == 0 ? 4 : 2);
    } else {
        throw std::invalid_argument("embedding CPU ainda nao suporta " + tensor_type_name(tensor.type));
    }
    if (token_id > std::numeric_limits<std::size_t>::max() / row_bytes ||
        (static_cast<std::size_t>(token_id) + 1) * row_bytes > weights.size())
        throw std::invalid_argument("buffer de pesos menor que a linha de embedding");

    const auto row = weights.subspan(static_cast<std::size_t>(token_id) * row_bytes, row_bytes);
    std::vector<float> output(width);
    if (tensor.type == 0) {
        for (std::size_t i = 0; i < width; ++i) output[i] = std::bit_cast<float>(read_u32(row, i * 4));
    } else if (tensor.type == 1 || tensor.type == 30) {
        for (std::size_t i = 0; i < width; ++i) {
            const auto bits = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(row[i * 2])) |
                              static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(row[i * 2 + 1]) << 8);
            output[i] = tensor.type == 30 ? bfloat16_to_float(bits) : half_to_float(bits);
        }
    } else if (tensor.type == 8) {
        std::array<float, 32> decoded{};
        for (std::size_t block = 0; block < width / 32; ++block) {
            dequantize_q8_0(row.subspan(block * 34, 34), decoded);
            std::copy(decoded.begin(), decoded.end(), output.begin() + static_cast<std::ptrdiff_t>(block * 32));
        }
    } else {
        std::array<float, 256> decoded{};
        const auto block_bytes = tensor.type == 12 ? std::size_t{144} : tensor.type == 13 ? std::size_t{176} : std::size_t{210};
        for (std::size_t block = 0; block < width / 256; ++block) {
            const auto bytes = row.subspan(block * block_bytes, block_bytes);
            if (tensor.type == 12) dequantize_q4_k(bytes, decoded);
            else if (tensor.type == 13) dequantize_q5_k(bytes, decoded);
            else dequantize_q6_k(bytes, decoded);
            std::copy(decoded.begin(), decoded.end(), output.begin() + static_cast<std::ptrdiff_t>(block * 256));
        }
    }
    return output;
}

std::vector<float> cpu_load_vector(const TensorInfo& tensor,
                                   std::span<const std::byte> values) {
    std::size_t count = 1;
    for (const auto dimension : tensor.dimensions) {
        if (dimension > std::numeric_limits<std::size_t>::max() / count)
            throw std::invalid_argument("vetor GGUF excede limite: " + tensor.name);
        count *= static_cast<std::size_t>(dimension);
    }
    const std::size_t scalar_bytes = tensor.type == 0 ? 4 : (tensor.type == 1 || tensor.type == 30) ? 2 : 0;
    if (scalar_bytes == 0)
        throw std::invalid_argument("vetor CPU exige F32 ou F16: " + tensor.name);
    if (count > values.size() / scalar_bytes)
        throw std::invalid_argument("buffer menor que vetor GGUF: " + tensor.name);
    std::vector<float> output(count);
    if (tensor.type == 0) {
        for (std::size_t i = 0; i < count; ++i) output[i] = std::bit_cast<float>(read_u32(values, i * 4));
    } else {
        for (std::size_t i = 0; i < count; ++i) {
            const auto bits = static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(values[i * 2])) |
                              static_cast<std::uint16_t>(std::to_integer<std::uint8_t>(values[i * 2 + 1]) << 8);
            output[i] = tensor.type == 30 ? bfloat16_to_float(bits) : half_to_float(bits);
        }
    }
    return output;
}

} // namespace ynix_ai_engine
