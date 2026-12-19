#include "ynix_ai_engine/quant.hpp"

#include <bit>
#include <cstdint>
#include <stdexcept>

namespace ynix_ai_engine {
namespace {

std::uint8_t u8(std::byte value) { return std::to_integer<std::uint8_t>(value); }
std::int8_t i8(std::byte value) { return static_cast<std::int8_t>(u8(value)); }

float fp16_to_float(std::uint16_t bits) {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    std::uint32_t exponent = (bits >> 10) & 0x1fu;
    std::uint32_t mantissa = bits & 0x3ffu;
    std::uint32_t result{};
    if (exponent == 0) {
        if (mantissa == 0) result = sign;
        else {
            int shift = 0;
            while ((mantissa & 0x400u) == 0) { mantissa <<= 1; ++shift; }
            mantissa &= 0x3ffu;
            result = sign | (static_cast<std::uint32_t>(127 - 14 - shift) << 23) | (mantissa << 13);
        }
    } else if (exponent == 0x1fu) {
        result = sign | 0x7f800000u | (mantissa << 13);
    } else {
        result = sign | ((exponent + (127 - 15)) << 23) | (mantissa << 13);
    }
    return std::bit_cast<float>(result);
}

float read_fp16(std::span<const std::byte> data, std::size_t offset) {
    const auto bits = static_cast<std::uint16_t>(u8(data[offset])) |
                      static_cast<std::uint16_t>(u8(data[offset + 1]) << 8);
    return fp16_to_float(bits);
}

void scale_min_k4(const std::byte* scales, int index, std::uint8_t& scale, std::uint8_t& minimum) {
    if (index < 4) {
        scale = u8(scales[index]) & 0x3fu;
        minimum = u8(scales[index + 4]) & 0x3fu;
    } else {
        scale = static_cast<std::uint8_t>((u8(scales[index + 4]) & 0x0fu) |
                                          ((u8(scales[index - 4]) >> 6) << 4));
        minimum = static_cast<std::uint8_t>((u8(scales[index + 4]) >> 4) |
                                            ((u8(scales[index]) >> 6) << 4));
    }
}

} // namespace

void dequantize_q4_k(std::span<const std::byte> block, std::span<float, 256> output) {
    if (block.size() < 144) throw std::invalid_argument("Q4_K block precisa ter 144 bytes");
    const float d = read_fp16(block, 0);
    const float dmin = read_fp16(block, 2);
    const auto* scales = block.data() + 4;
    const auto* quants = block.data() + 16;
    for (int pair = 0; pair < 4; ++pair) {
        std::uint8_t scale_low{}, minimum_low{}, scale_high{}, minimum_high{};
        scale_min_k4(scales, pair * 2, scale_low, minimum_low);
        scale_min_k4(scales, pair * 2 + 1, scale_high, minimum_high);
        const int base = pair * 64;
        const int quant_base = pair * 32;
        for (int i = 0; i < 32; ++i) {
            const auto packed = u8(quants[quant_base + i]);
            output[base + i] = d * scale_low * (packed & 0x0f) - dmin * minimum_low;
            output[base + 32 + i] = d * scale_high * (packed >> 4) - dmin * minimum_high;
        }
    }
}

void dequantize_q5_k(std::span<const std::byte> block, std::span<float, 256> output) {
    if (block.size() < 176) throw std::invalid_argument("Q5_K block precisa ter 176 bytes");
    const float d = read_fp16(block, 0);
    const float dmin = read_fp16(block, 2);
    const auto* scales = block.data() + 4;
    const auto* high = block.data() + 16;
    const auto* low = block.data() + 48;
    for (int group = 0; group < 8; ++group) {
        std::uint8_t scale{}, minimum{};
        scale_min_k4(scales, group, scale, minimum);
        const int chunk = group / 2;
        const bool upper = (group & 1) != 0;
        const auto high_mask = static_cast<std::uint8_t>(1u << (chunk * 2 + (upper ? 1 : 0)));
        const float ds = d * scale;
        const float dm = dmin * minimum;
        for (int i = 0; i < 32; ++i) {
            const auto packed = u8(low[chunk * 32 + i]);
            const auto q4 = upper ? packed >> 4 : packed & 0x0f;
            const auto q5 = q4 + ((u8(high[i]) & high_mask) ? 16 : 0);
            output[group * 32 + i] = ds * q5 - dm;
        }
    }
}

void dequantize_q6_k(std::span<const std::byte> block, std::span<float, 256> output) {
    if (block.size() < 210) throw std::invalid_argument("Q6_K block precisa ter 210 bytes");
    const auto* ql = block.data();
    const auto* qh = block.data() + 128;
    const auto* scales = block.data() + 192;
    const float d = read_fp16(block, 208);
    for (int half = 0; half < 2; ++half) {
        const int ql_base = half * 64;
        const int qh_base = half * 32;
        const int scale_base = half * 8;
        const int out_base = half * 128;
        for (int i = 0; i < 32; ++i) {
            const auto high = u8(qh[qh_base + i]);
            const auto q1 = static_cast<int>((u8(ql[ql_base + i]) & 0x0f) | ((high & 0x03) << 4)) - 32;
            const auto q2 = static_cast<int>((u8(ql[ql_base + 32 + i]) & 0x0f) | ((high & 0x0c) << 2)) - 32;
            const auto q3 = static_cast<int>((u8(ql[ql_base + i]) >> 4) | ((high & 0x30) >> 0)) - 32;
            const auto q4 = static_cast<int>((u8(ql[ql_base + 32 + i]) >> 4) | ((high & 0xc0) >> 2)) - 32;
            const int scale_group = i / 16;
            output[out_base + i] = d * i8(scales[scale_base + scale_group]) * q1;
            output[out_base + 32 + i] = d * i8(scales[scale_base + scale_group + 2]) * q2;
            output[out_base + 64 + i] = d * i8(scales[scale_base + scale_group + 4]) * q3;
            output[out_base + 96 + i] = d * i8(scales[scale_base + scale_group + 6]) * q4;
        }
    }
}

void dequantize_q8_0(std::span<const std::byte> block, std::span<float, 32> output) {
    if (block.size() < 34) throw std::invalid_argument("Q8_0 block precisa ter 34 bytes");
    const float d = read_fp16(block, 0);
    for (int i = 0; i < 32; ++i) output[i] = d * i8(block[2 + i]);
}

} // namespace ynix_ai_engine
