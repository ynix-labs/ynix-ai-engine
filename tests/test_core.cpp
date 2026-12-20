#include "ynix_ai_engine/cpu.hpp"
#include "ynix_ai_engine/model.hpp"
#include "ynix_ai_engine/ops.hpp"
#include "ynix_ai_engine/quant.hpp"
#include "ynix_ai_engine/tokenizer.hpp"
#include "ynix_ai_engine/runtime.hpp"
#include "ynix_ai_engine/json.hpp"
#include "../src/sampler.hpp"

#include <array>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void near(float actual, float expected, float tolerance, const char* message) {
    if (std::abs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(message) + " (actual=" + std::to_string(actual) +
                                 ", expected=" + std::to_string(expected) +
                                 ", tolerance=" + std::to_string(tolerance) + ")");
}

void test_q4_k_decode() {
    std::array<std::byte, 144> block{};
    block[1] = std::byte{0x3c}; // d = 1 in FP16
    block[4] = std::byte{1};
    block[5] = std::byte{1};
    block[16] = std::byte{0x21};
    std::array<float, 256> output{};
    ynix_ai_engine::dequantize_q4_k(block, output);
    near(output[0], 1.0f, 1e-6f, "Q4_K low nibble/group mapping incorrect");
    near(output[32], 2.0f, 1e-6f, "Q4_K high nibble/group mapping incorrect");
    near(output[64], 0.0f, 1e-6f, "Q4_K unused group should decode to zero");
}

void test_quantized_fp16_subnormal_scales() {
    std::array<std::byte, 144> q4{};
    q4[0] = std::byte{0x01}; // smallest positive FP16 subnormal in d
    q4[4] = std::byte{1};
    q4[16] = std::byte{1};
    std::array<float, 256> q4_output{};
    ynix_ai_engine::dequantize_q4_k(q4, q4_output);
    near(q4_output[0], std::ldexp(1.0f, -24), 1e-12f, "Q4_K FP16 subnormal scale was decoded incorrectly");

    std::array<std::byte, 210> q6{};
    q6[0] = std::byte{1};
    q6[192] = std::byte{1};
    q6[208] = std::byte{1}; // smallest positive FP16 subnormal in d
    std::array<float, 256> q6_output{};
    ynix_ai_engine::dequantize_q6_k(q6, q6_output);
    near(q6_output[0], -31.0f * std::ldexp(1.0f, -24), 1e-12f,
         "Q6_K FP16 subnormal scale was decoded incorrectly");
}

void test_q6_k_decode() {
    std::array<std::byte, 210> block{};
    block[0] = std::byte{1};
    block[192] = std::byte{1};
    block[208] = std::byte{0};
    block[209] = std::byte{0x3c}; // d = 1 in FP16
    std::array<float, 256> output{};
    ynix_ai_engine::dequantize_q6_k(block, output);
    near(output[0], -31.0f, 1e-6f, "Q6_K low quant extraction incorrect");
    near(output[1], -32.0f, 1e-6f, "Q6_K signed quant offset incorrect");
}

void test_q5_k_and_q8_0_decode() {
    std::array<std::byte, 176> q5{};
    q5[1] = std::byte{0x3c};
    q5[4] = std::byte{1};
    q5[5] = std::byte{1};
    q5[16] = std::byte{3}; // high bit for the first low and high nibble groups
    std::array<float, 256> q5_values{};
    ynix_ai_engine::dequantize_q5_k(q5, q5_values);
    near(q5_values[0], 16.0f, 1e-6f, "Q5_K low group high-bit decoding incorrect");
    near(q5_values[32], 16.0f, 1e-6f, "Q5_K high group high-bit decoding incorrect");

    std::array<std::byte, 34> q8{};
    q8[1] = std::byte{0x3c};
    q8[2] = std::byte{0xfe}; // -2 in signed int8
    std::array<float, 32> q8_values{};
    ynix_ai_engine::dequantize_q8_0(q8, q8_values);
    near(q8_values[0], -2.0f, 1e-6f, "Q8_0 signed quant decoding incorrect");
}

void test_cpu_matvec_f32() {
    const std::array<float, 4> raw{1, 2, 3, 4};
    std::array<std::byte, sizeof(raw)> bytes{};
    std::memcpy(bytes.data(), raw.data(), sizeof(raw));
    const ynix_ai_engine::TensorInfo tensor{"dense", {2, 2}, 0, 0};
    const std::array<float, 2> input{5, 6};
    const auto output = ynix_ai_engine::cpu_matvec(tensor, bytes, input);
    near(output[0], 17, 1e-6f, "F32 matvec row zero incorrect");
    near(output[1], 39, 1e-6f, "F32 matvec row one incorrect");

    constexpr std::size_t batch_rows = 160;
    std::vector<float> large_weights(batch_rows * 2);
    for (std::size_t i = 0; i < large_weights.size(); ++i)
        large_weights[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.125f;
    std::vector<std::byte> large_bytes(large_weights.size() * sizeof(float));
    std::memcpy(large_bytes.data(), large_weights.data(), large_bytes.size());
    const ynix_ai_engine::TensorInfo large_tensor{"large_dense", {2, batch_rows}, 0, 0};
    const std::array<ynix_ai_engine::CpuMatVecRequest, 3> requests{{
        {&large_tensor, large_bytes}, {&large_tensor, large_bytes}, {&large_tensor, large_bytes}}};
    const auto batched = ynix_ai_engine::cpu_matvec_batch(requests, input);
    require(batched.size() == requests.size(), "CPU batched matvec returned wrong projection count");
    const auto large_reference = ynix_ai_engine::cpu_matvec(large_tensor, large_bytes, input);
    for (const auto& result : batched)
        require(result == large_reference, "parallel CPU batched matvec differs from independent projections");
}

void test_cpu_bf16_paths() {
    // BF16 little-endian bit patterns for 1, 2, 3, 4, and a 2x2 matrix.
    const std::array<std::uint16_t, 4> bits{0x3f80, 0x4000, 0x4040, 0x4080};
    std::array<std::byte, sizeof(bits)> weights{};
    std::memcpy(weights.data(), bits.data(), sizeof(bits));
    const ynix_ai_engine::TensorInfo matrix{"bf16_matrix", {2, 2}, 30, 0};
    const std::array<float, 2> input{5, 6};
    const auto output = ynix_ai_engine::cpu_matvec(matrix, weights, input);
    near(output[0], 17, 1e-6f, "BF16 matvec row zero incorrect");
    near(output[1], 39, 1e-6f, "BF16 matvec row one incorrect");

    const ynix_ai_engine::TensorInfo vector{"bf16_vector", {4}, 30, 0};
    const auto loaded = ynix_ai_engine::cpu_load_vector(vector, weights);
    near(loaded[0], 1, 1e-6f, "BF16 vector load first value incorrect");
    near(loaded[3], 4, 1e-6f, "BF16 vector load last value incorrect");

    const ynix_ai_engine::TensorInfo embedding{"bf16_embedding", {2, 2}, 30, 0};
    const auto embedded = ynix_ai_engine::cpu_embedding(embedding, weights, 1);
    near(embedded[0], 3, 1e-6f, "BF16 embedding first value incorrect");
    near(embedded[1], 4, 1e-6f, "BF16 embedding second value incorrect");
}

void test_cpu_quantized_matvec() {
    constexpr std::size_t width = 512;
    constexpr std::size_t rows = 3;
    constexpr std::size_t blocks_per_row = width / 256;
    std::array<float, width> input{};
    for (std::size_t i = 0; i < width; ++i)
        input[i] = std::sin(static_cast<float>(i) * 0.03125f);

    for (const std::uint32_t type : {12u, 14u, 8u, 13u}) {
        const std::size_t block_width = type == 8 ? 32 : 256;
        const std::size_t block_bytes = type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210;
        const std::size_t blocks_per_row = width / block_width;
        std::vector<std::byte> weights(rows * blocks_per_row * block_bytes, std::byte{0});
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
                auto* block = weights.data() + (row * blocks_per_row + block_index) * block_bytes;
                if (type == 8) {
                    block[1] = std::byte{0x3c};
                    for (std::size_t i = 2; i < block_bytes; ++i)
                        block[i] = static_cast<std::byte>((i * 13u + row * 7u + block_index * 5u) & 0xffu);
                } else if (type == 12) {
                    block[1] = std::byte{0x3c};
                    for (std::size_t i = 4; i < 12; ++i) block[i] = std::byte{1};
                    for (std::size_t i = 16; i < block_bytes; ++i)
                        block[i] = static_cast<std::byte>((i * 13u + row * 7u + block_index * 5u) & 0xffu);
                } else if (type == 13) {
                    block[1] = std::byte{0x3c};
                    block[4] = std::byte{1}; block[5] = std::byte{1};
                    for (std::size_t i = 6; i < 16; ++i) block[i] = std::byte{1};
                    for (std::size_t i = 16; i < 48; ++i)
                        block[i] = static_cast<std::byte>((i * 11u + row * 5u + block_index * 9u) & 0xffu);
                    for (std::size_t i = 48; i < block_bytes; ++i)
                        block[i] = static_cast<std::byte>((i * 17u + row * 3u + block_index * 7u) & 0xffu);
                } else {
                    for (std::size_t i = 0; i < 128; ++i)
                        block[i] = static_cast<std::byte>((i * 17u + row * 3u + block_index * 7u) & 0xffu);
                    for (std::size_t i = 128; i < 192; ++i)
                        block[i] = static_cast<std::byte>((i * 11u + row * 5u + block_index * 9u) & 0xffu);
                    for (std::size_t i = 192; i < 208; ++i) block[i] = std::byte{1};
                    block[209] = std::byte{0x3c};
                }
            }
        }

        const ynix_ai_engine::TensorInfo tensor{"cpu_quantized", {width, rows}, type, 0};
        const auto actual = ynix_ai_engine::cpu_matvec(tensor, weights, input);
        require(actual.size() == rows, "CPU quantized GEMV returned wrong width");
        const std::array<ynix_ai_engine::CpuMatVecRequest, 3> requests{{
            {&tensor, weights}, {&tensor, weights}, {&tensor, weights}}};
        const auto batched = ynix_ai_engine::cpu_matvec_batch(requests, input);
        require(batched.size() == requests.size(), "quantized CPU batch returned wrong projection count");
        for (const auto& result : batched)
            require(result == actual, "quantized CPU batch differs from independent matvec");
        for (std::size_t row = 0; row < rows; ++row) {
            float expected = 0.0f;
            std::array<float, 256> decoded{};
            for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
                const auto offset = (row * blocks_per_row + block_index) * block_bytes;
                const auto block = std::span<const std::byte>(weights).subspan(offset, block_bytes);
                if (type == 8) {
                    std::array<float, 32> q8{};
                    ynix_ai_engine::dequantize_q8_0(block, q8);
                    for (std::size_t i = 0; i < q8.size(); ++i) expected += q8[i] * input[block_index * q8.size() + i];
                } else {
                    if (type == 12) ynix_ai_engine::dequantize_q4_k(block, decoded);
                    else if (type == 13) ynix_ai_engine::dequantize_q5_k(block, decoded);
                    else ynix_ai_engine::dequantize_q6_k(block, decoded);
                    for (std::size_t i = 0; i < decoded.size(); ++i) {
                        float value = input[block_index * decoded.size() + i];
                        if (type == 12) {
                            float maximum = 0.0f;
                            float signed_maximum = 0.0f;
                            for (std::size_t j = 0; j < decoded.size(); ++j) {
                                const auto candidate = input[block_index * decoded.size() + j];
                                if (std::abs(candidate) > maximum) {
                                    maximum = std::abs(candidate);
                                    signed_maximum = candidate;
                                }
                            }
                            if (maximum != 0.0f) {
                                const float inverse_scale = -127.0f / signed_maximum;
                                const auto quantized = static_cast<int>(std::nearbyint(inverse_scale * value));
                                value = (1.0f / inverse_scale) * static_cast<float>(std::min(127, quantized));
                            }
                        }
                        expected += decoded[i] * value;
                    }
                }
            }
            near(actual[row], expected, type == 12 ? 2e-3f : 1e-5f,
                 "CPU quantized GEMV differs from decoded-block reference");
        }
    }
}

void test_vulkan_quantized_matvec() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan GEMV test skipped: " << error.what() << '\n';
        return;
    }
    require(backend->available_device_local_memory_bytes() <= backend->device_local_memory_budget_bytes(),
            "Vulkan available memory exceeds reported budget");
    require(backend->weight_cache_budget_bytes() <= backend->available_device_local_memory_bytes(),
            "Vulkan weight cache exceeds currently available local memory");
    constexpr std::size_t width = 512;
    constexpr std::size_t rows = 5; // Exercises a partial output-row tile when width is 2 or 4.
    constexpr std::size_t blocks_per_row = width / 256;
    std::array<float, width> input{};
    for (std::size_t i = 0; i < width; ++i) input[i] = std::sin(static_cast<float>(i) * 0.03125f);

    // The Vulkan weight cache is keyed by the address of immutable mapped weights.
    // Keep synthetic buffers alive for this backend's full lifetime to match that contract.
    std::vector<std::vector<std::byte>> cached_test_weights;
    cached_test_weights.reserve(6);
    for (const std::uint32_t type : {12u, 14u, 8u, 13u, 1u, 30u}) {
        const std::size_t block_width = type == 8 ? 32 : type == 1 || type == 30 ? width : 256;
        const std::size_t block_bytes = type == 8 ? 34 : type == 12 ? 144 :
                                        type == 13 ? 176 : type == 14 ? 210 : width * 2;
        const std::size_t blocks_per_row = width / block_width;
        cached_test_weights.emplace_back(rows * blocks_per_row * block_bytes, std::byte{0});
        auto& weights = cached_test_weights.back();
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
                auto* block = weights.data() + (row * blocks_per_row + block_index) * block_bytes;
                if (type == 8) {
                    block[1] = std::byte{0x3c};
                    for (std::size_t i = 2; i < block_bytes; ++i)
                        block[i] = static_cast<std::byte>((i * 13u + row * 7u + block_index * 5u) & 0xffu);
                } else if (type == 12) {
                    block[1] = std::byte{0x3c};
                    for (std::size_t i = 4; i < 12; ++i) block[i] = std::byte{1};
                    for (std::size_t i = 16; i < 144; ++i)
                        block[i] = static_cast<std::byte>((i * 13u + row * 7u + block_index * 5u) & 0xffu);
                } else if (type == 13) {
                    block[1] = std::byte{0x3c};
                    block[4] = std::byte{1}; block[5] = std::byte{1};
                    for (std::size_t i = 6; i < 16; ++i) block[i] = std::byte{1};
                    for (std::size_t i = 16; i < 48; ++i)
                        block[i] = static_cast<std::byte>((i * 11u + row * 5u + block_index * 9u) & 0xffu);
                    for (std::size_t i = 48; i < block_bytes; ++i)
                        block[i] = static_cast<std::byte>((i * 17u + row * 3u + block_index * 7u) & 0xffu);
                } else if (type == 14) {
                    for (std::size_t i = 0; i < 128; ++i)
                        block[i] = static_cast<std::byte>((i * 17u + row * 3u + block_index * 7u) & 0xffu);
                    for (std::size_t i = 128; i < 192; ++i)
                        block[i] = static_cast<std::byte>((i * 11u + row * 5u + block_index * 9u) & 0xffu);
                    for (std::size_t i = 192; i < 208; ++i) block[i] = std::byte{1};
                    block[209] = std::byte{0x3c};
                } else {
                    for (std::size_t i = 0; i < width; ++i) {
                        const std::uint16_t bits = type == 1
                            ? ((i & 1u) == 0u ? std::uint16_t{0x3c00} : std::uint16_t{0x3800})
                            : ((i & 1u) == 0u ? std::uint16_t{0x3f80} : std::uint16_t{0x3f00});
                        block[i * 2] = static_cast<std::byte>(bits & 0xffu);
                        block[i * 2 + 1] = static_cast<std::byte>(bits >> 8u);
                    }
                }
            }
        }
        const ynix_ai_engine::TensorInfo tensor{"gpu_quantized", {width, rows}, type, 0};
        const auto expected = ynix_ai_engine::cpu_matvec(tensor, weights, input);
        auto gpu_expected = expected;
        if (type == 12) {
            // Vulkan currently consumes F32 activations, while the CPU Q4_K
            // reference mirrors GGML's Q8_K activation path.
            for (std::size_t row = 0; row < rows; ++row) {
                gpu_expected[row] = 0.0f;
                std::array<float, 256> decoded{};
                for (std::size_t block_index = 0; block_index < blocks_per_row; ++block_index) {
                    const auto offset = (row * blocks_per_row + block_index) * 144;
                    ynix_ai_engine::dequantize_q4_k(
                        std::span<const std::byte>(weights).subspan(offset, 144), decoded);
                    for (std::size_t i = 0; i < decoded.size(); ++i)
                        gpu_expected[row] += decoded[i] * input[block_index * decoded.size() + i];
                }
            }
        }
        const auto actual = backend->try_matvec(tensor, weights, input);
        require(actual.has_value(), "Vulkan quantized GEMV did not execute");
        require(backend->queue_submission_count() == backend->fence_wait_count(),
                "Vulkan submission and fence-wait counters diverged");
        require(backend->weight_upload_submission_count() <= backend->queue_submission_count(),
                "Vulkan weight-upload counter exceeds total submissions");
        require(actual->size() == expected.size(), "Vulkan quantized GEMV returned wrong width");
        // Paired Q6_K accumulation changes the F32 reduction grouping by a
        // few ulps; keep the bound below 2e-3 absolute for that format.
        const float tolerance = type == 12 ? 2e-3f : type == 8 || type == 13 ? 2e-3f :
                                type == 14 ? 2e-3f : 5e-4f;
        for (std::size_t i = 0; i < rows; ++i) {
            if (std::abs((*actual)[i] - gpu_expected[i]) > tolerance)
                throw std::runtime_error("Vulkan quantized GEMV differs from CPU reference for GGML type " +
                    std::to_string(type) + ": GPU=" + std::to_string((*actual)[i]) +
                    ", CPU F32=" + std::to_string(gpu_expected[i]));
        }

        const ynix_ai_engine::TensorInfo half_tensor{"gpu_quantized_half", {width, rows / 2}, type, 0};
        const auto half_weights = std::span<const std::byte>(weights).first(weights.size() / 2);
        const auto half_expected = backend->try_matvec(half_tensor, half_weights, input);
        require(half_expected.has_value(), "Vulkan variable-width single projection did not execute");
        const std::array<ynix_ai_engine::VulkanMatVecRequest, 3> requests{{
            {&tensor, weights}, {&half_tensor, half_weights}, {&tensor, weights}}};
        const auto batch = backend->try_matvec_batch(requests, input);
        require(batch.has_value(), "Vulkan batched quantized GEMV did not execute");
        require(batch->size() == requests.size(), "Vulkan batched GEMV returned wrong projection count");
        require((*batch)[0].size() == rows && (*batch)[1].size() == rows / 2 &&
                (*batch)[2].size() == rows, "Vulkan batched GEMV returned wrong output widths");
        for (std::size_t i = 0; i < rows; ++i) {
            near((*batch)[0][i], gpu_expected[i], tolerance, "first batched Vulkan projection differs from F32 reference");
            near((*batch)[2][i], gpu_expected[i], tolerance, "third batched Vulkan projection differs from F32 reference");
        }
        for (std::size_t i = 0; i < rows / 2; ++i) {
            if (std::abs((*batch)[1][i] - (*half_expected)[i]) > tolerance)
                throw std::runtime_error("variable-width batched projection mismatch for type " +
                    std::to_string(type) + ": GPU=" + std::to_string((*batch)[1][i]) +
                    ", reference=" + std::to_string((*half_expected)[i]));
        }

        constexpr std::size_t token_count = 17; // Covers two full tiles and a one-token tail.
        std::vector<float> token_inputs(token_count * width);
        for (std::size_t token = 0; token < token_count; ++token)
            for (std::size_t i = 0; i < width; ++i)
                token_inputs[token * width + i] = input[i] * static_cast<float>(token + 1);
        const auto token_batch = backend->try_matvec_token_batch(requests, token_inputs, token_count, width);
        require(token_batch.has_value(), "Vulkan token-batched GEMV did not execute");
        require(token_batch->size() == requests.size(), "token-batched GEMV returned wrong projection count");
        const std::array<const ynix_ai_engine::TensorInfo*, 3> request_tensors{
            &tensor, &half_tensor, &tensor};
        const std::array<std::span<const std::byte>, 3> request_weights{
            weights, half_weights, weights};
        for (std::size_t request = 0; request < requests.size(); ++request) {
            const auto output_width = static_cast<std::size_t>(request_tensors[request]->dimensions[1]);
            require((*token_batch)[request].size() == token_count * output_width,
                    "token-batched GEMV returned wrong output shape");
            for (std::size_t token = 0; token < token_count; ++token) {
                const auto token_input = std::span<const float>(token_inputs).subspan(token * width, width);
                const auto expected_token = backend->try_matvec(
                    *request_tensors[request], request_weights[request], token_input);
                require(expected_token.has_value(), "single-token GEMV reference did not execute");
                for (std::size_t row = 0; row < output_width; ++row) {
                    const auto message = "token-batched Vulkan GEMV mismatch: type=" + std::to_string(type) +
                        ", request=" + std::to_string(request) + ", token=" + std::to_string(token) +
                        ", row=" + std::to_string(row);
                    near((*token_batch)[request][token * output_width + row], (*expected_token)[row], tolerance,
                         message.c_str());
                }
            }
        }
    }

    constexpr std::size_t chunked_rows = 65536; // Exceeds Vulkan's minimum X dispatch limit of 65535.
    const std::vector<std::byte> chunked_weights(chunked_rows * 144, std::byte{0});
    const ynix_ai_engine::TensorInfo chunked_tensor{"gpu_chunked", {256, chunked_rows}, 12, 0};
    const std::array<float, 256> chunked_input{};
    const auto chunked_result = backend->try_matvec(chunked_tensor, chunked_weights, chunked_input);
    require(chunked_result.has_value(), "Vulkan chunked GEMV did not execute");
    require(chunked_result->size() == chunked_rows, "Vulkan chunked GEMV returned wrong output width");
    near((*chunked_result)[0], 0.0f, 1e-6f, "first Vulkan chunk produced nonzero output for zero weights");
    near(chunked_result->back(), 0.0f, 1e-6f, "last Vulkan chunk produced nonzero output for zero weights");
    require(backend->cached_weight_bytes() > 0, "Vulkan allocation metrics did not track resident weights");
    require(backend->peak_device_local_allocation_bytes() >= backend->cached_weight_bytes(),
            "Vulkan peak allocation metric is smaller than its resident weight allocations");

    ynix_ai_engine::VulkanBackend constrained_backend(1);
    const std::vector<std::byte> fallback_weights(rows * blocks_per_row * 144, std::byte{0});
    const ynix_ai_engine::TensorInfo fallback_tensor{"budget_fallback", {width, rows}, 12, 0};
    const auto gpu_result = constrained_backend.try_matvec(fallback_tensor, fallback_weights, input);
    require(!gpu_result.has_value(), "Vulkan ignored the configured weight-cache budget");
    require(constrained_backend.cached_weight_bytes() == 0, "Vulkan cached weights over its configured budget");
    const auto cpu_fallback = ynix_ai_engine::cpu_matvec(fallback_tensor, fallback_weights, input);
    require(cpu_fallback.size() == rows, "CPU fallback did not return all tensor rows");
    for (const auto value : cpu_fallback) near(value, 0.0f, 1e-6f, "CPU fallback result is incorrect");
}

void test_vulkan_batched_weight_uploads() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan batched weight upload test skipped: " << error.what() << '\n';
        return;
    }

    const std::array<ynix_ai_engine::TensorInfo, 3> tensors{{
        {"upload_a", {4, 2}, 0, 0}, {"upload_b", {4, 2}, 0, 0}, {"upload_c", {4, 2}, 0, 0}}};
    const std::array<std::array<float, 8>, 3> weight_values{{
        {1, 2, 3, 4, 2, 3, 4, 5},
        {2, 0, 0, 2, -1, 1, -1, 1},
        {0.5f, -1, 2, 1, 3, 2, 1, -1}}};
    std::array<std::vector<std::byte>, 3> weight_bytes;
    std::array<ynix_ai_engine::VulkanMatVecRequest, 3> requests{};
    for (std::size_t i = 0; i < requests.size(); ++i) {
        weight_bytes[i].resize(sizeof(weight_values[i]));
        std::memcpy(weight_bytes[i].data(), weight_values[i].data(), weight_bytes[i].size());
        requests[i] = {&tensors[i], weight_bytes[i]};
    }
    const std::array<float, 4> input{1, 2, 3, 4};
    const auto outputs = backend->try_matvec_batch(requests, input);
    require(outputs.has_value(), "Vulkan projection batch with cold weights did not execute");
    require(outputs->size() == requests.size(), "Vulkan cold-weight batch returned wrong projection count");
    require(backend->weight_upload_submission_count() == 1,
            "Vulkan did not combine cold projection weights into one upload submission");
    require(backend->queue_submission_count() == 1 && backend->fence_wait_count() == 1,
            "Vulkan cold-weight batch should combine upload and compute into one wait");
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto expected = ynix_ai_engine::cpu_matvec(tensors[i], weight_bytes[i], input);
        for (std::size_t row = 0; row < expected.size(); ++row)
            near((*outputs)[i][row], expected[row], 1e-5f,
                 "Vulkan projection result changed while batching cold weight uploads");
    }
}

void test_vulkan_causal_attention_and_output_projection() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan causal attention test skipped: " << error.what() << '\n';
        return;
    }

    constexpr std::size_t query_heads = 4, kv_heads = 2, head_dimension = 4, query_width = 16, kv_width = 8;
    const ynix_ai_engine::TensorInfo projection{"attention_output", {query_width, query_width}, 0, 0};
    std::vector<float> weight_values(query_width * query_width);
    for (std::size_t i = 0; i < weight_values.size(); ++i)
        weight_values[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.03125f;
    std::vector<std::byte> weight_bytes(weight_values.size() * sizeof(float));
    std::memcpy(weight_bytes.data(), weight_values.data(), weight_bytes.size());

    ynix_ai_engine::CpuKvCache reference(1, 8, query_heads, kv_heads, head_dimension);
    backend->reset_submission_counters();
    std::size_t position = 0;
    for (const std::size_t chunk_size : {std::size_t{5}, std::size_t{2}}) {
        std::vector<float> queries(chunk_size * query_width);
        std::vector<float> keys(chunk_size * kv_width);
        std::vector<float> values(chunk_size * kv_width);
        for (std::size_t i = 0; i < queries.size(); ++i)
            queries[i] = std::sin(static_cast<float>(position * query_width + i) * 0.13f);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            const auto absolute = position * kv_width + i;
            keys[i] = std::cos(static_cast<float>(absolute) * 0.19f);
            values[i] = std::sin(static_cast<float>(absolute) * 0.07f) * 0.5f;
        }
        for (std::size_t token = 0; token < chunk_size; ++token)
            reference.append(0, position + token,
                             std::span<const float>(keys).subspan(token * kv_width, kv_width),
                             std::span<const float>(values).subspan(token * kv_width, kv_width));

        const auto outputs = backend->try_attention_output_batch(
            0, position, 8, chunk_size, query_heads, kv_heads, head_dimension,
            queries, keys, values, projection, weight_bytes);
        require(outputs.has_value(), "Vulkan attention+projection batch did not execute");
        require(outputs->size() == chunk_size * query_width,
                "Vulkan attention+projection batch returned the wrong shape");
        for (std::size_t token = 0; token < chunk_size; ++token) {
            std::vector<float> attended(query_width);
            reference.attend(0, position + token,
                std::span<const float>(queries).subspan(token * query_width, query_width), attended);
            const auto expected = ynix_ai_engine::cpu_matvec(projection, weight_bytes, attended);
            for (std::size_t i = 0; i < query_width; ++i)
                near((*outputs)[token * query_width + i], expected[i], 2e-4f,
                     "Vulkan causal attention differs from CPU attention+projection");
        }
        position += chunk_size;
    }
    require(backend->queue_submission_count() == 2 && backend->fence_wait_count() == 2,
            "Vulkan attention and output projection did not stay in one submit per batch");
    require(backend->weight_upload_submission_count() == 1,
            "Vulkan attention output weights were not uploaded with their first projection");

    // Exercise the exact prefill split used when a prompt crosses the
    // 512-token dispatch limit. The second call must attend to the full prefix
    // copied by the first call, including the newly appended token at 512.
    backend->reset_kv_cache();
    ynix_ai_engine::CpuKvCache boundary_reference(1, 513, query_heads, kv_heads, head_dimension);
    std::vector<float> boundary_queries(513 * query_width);
    std::vector<float> boundary_keys(513 * kv_width);
    std::vector<float> boundary_values(513 * kv_width);
    for (std::size_t i = 0; i < boundary_queries.size(); ++i)
        boundary_queries[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (std::size_t i = 0; i < boundary_keys.size(); ++i) {
        boundary_keys[i] = std::cos(static_cast<float>(i) * 0.017f);
        boundary_values[i] = std::sin(static_cast<float>(i) * 0.019f) * 0.5f;
    }
    for (std::size_t token = 0; token < boundary_queries.size() / query_width; ++token)
        boundary_reference.append(0, token,
            std::span<const float>(boundary_keys).subspan(token * kv_width, kv_width),
            std::span<const float>(boundary_values).subspan(token * kv_width, kv_width));
    for (const auto [position, count] : {std::pair<std::size_t, std::size_t>{0, 512}, {512, 1}}) {
        const auto outputs = backend->try_attention_output_batch(
            0, position, 513, count, query_heads, kv_heads, head_dimension,
            std::span<const float>(boundary_queries).subspan(position * query_width, count * query_width),
            std::span<const float>(boundary_keys).subspan(position * kv_width, count * kv_width),
            std::span<const float>(boundary_values).subspan(position * kv_width, count * kv_width),
            projection, weight_bytes);
        require(outputs.has_value(), "Vulkan attention failed across the 512-token prefill boundary");
        for (std::size_t token = 0; token < count; ++token) {
            const auto absolute_position = position + token;
            std::vector<float> attended(query_width);
            boundary_reference.attend(0, absolute_position,
                std::span<const float>(boundary_queries).subspan(absolute_position * query_width, query_width),
                attended);
            const auto expected = ynix_ai_engine::cpu_matvec(projection, weight_bytes, attended);
            for (std::size_t i = 0; i < query_width; ++i)
                near((*outputs)[token * query_width + i], expected[i], 2e-4f,
                     "Vulkan causal attention lost prefix data across the 512-token boundary");
        }
    }

    // A later request may reserve a larger context. The cache is reset between
    // generations, so it can safely grow before the first token of that request.
    backend->reset_kv_cache();
    ynix_ai_engine::CpuKvCache expanded_reference(1, 16, query_heads, kv_heads, head_dimension);
    std::vector<float> query(query_width), key(kv_width), value(kv_width);
    for (std::size_t i = 0; i < query.size(); ++i) query[i] = std::sin(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < key.size(); ++i) {
        key[i] = std::cos(static_cast<float>(i) * 0.17f);
        value[i] = std::sin(static_cast<float>(i) * 0.23f);
    }
    expanded_reference.append(0, 0, key, value);
    const auto expanded = backend->try_attention_output_batch(
        0, 0, 16, 1, query_heads, kv_heads, head_dimension,
        query, key, value, projection, weight_bytes);
    require(expanded.has_value(), "Vulkan KV cache did not grow for a larger request");
    std::vector<float> expanded_attended(query_width);
    expanded_reference.attend(0, 0, query, expanded_attended);
    const auto expanded_expected = ynix_ai_engine::cpu_matvec(projection, weight_bytes, expanded_attended);
    for (std::size_t i = 0; i < query_width; ++i)
        near((*expanded)[i], expanded_expected[i], 2e-4f,
             "grown Vulkan KV cache differs from CPU attention+projection");

    backend->reset_kv_cache();
    backend->reset_submission_counters();
    constexpr std::size_t fused_tokens = 3, intermediate_width = 7;
    const auto make_prefill_weights = [](std::size_t count, float scale, std::size_t phase) {
        std::vector<float> result(count);
        for (std::size_t i = 0; i < count; ++i)
            result[i] = std::sin(static_cast<float>(i + phase) * 0.23f) * scale;
        return result;
    };
    const auto to_prefill_bytes = [](const std::vector<float>& weights) {
        std::vector<std::byte> result(weights.size() * sizeof(float));
        std::memcpy(result.data(), weights.data(), result.size());
        return result;
    };
    const ynix_ai_engine::TensorInfo gate_tensor{"prefill_gate", {query_width, intermediate_width}, 0, 0};
    const ynix_ai_engine::TensorInfo up_tensor{"prefill_up", {query_width, intermediate_width}, 0, 0};
    const ynix_ai_engine::TensorInfo down_tensor{"prefill_down", {intermediate_width, query_width}, 0, 0};
    const auto gate_weights = to_prefill_bytes(make_prefill_weights(query_width * intermediate_width, 0.12f, 83));
    const auto up_weights = to_prefill_bytes(make_prefill_weights(query_width * intermediate_width, 0.14f, 89));
    const auto down_weights = to_prefill_bytes(make_prefill_weights(query_width * intermediate_width, 0.1f, 97));
    const std::array<ynix_ai_engine::VulkanMatVecRequest, 3> ffn_requests{{
        {&gate_tensor, gate_weights}, {&up_tensor, up_weights}, {&down_tensor, down_weights}}};
    std::vector<float> ffn_residual(fused_tokens * query_width);
    for (std::size_t i = 0; i < ffn_residual.size(); ++i)
        ffn_residual[i] = std::sin(static_cast<float>(i) * 0.17f);
    const auto ffn_norm = make_prefill_weights(query_width, 0.13f, 101);
    const ynix_ai_engine::VulkanFfnRequest ffn{
        ffn_residual, ffn_norm, ffn_requests, 1e-6f};
    std::vector<float> fused_queries(fused_tokens * query_width);
    std::vector<float> fused_keys(fused_tokens * kv_width);
    std::vector<float> fused_values(fused_tokens * kv_width);
    ynix_ai_engine::CpuKvCache fused_reference(1, 8, query_heads, kv_heads, head_dimension);
    for (std::size_t token = 0; token < fused_tokens; ++token) {
        for (std::size_t i = 0; i < query_width; ++i)
            fused_queries[token * query_width + i] = std::sin(static_cast<float>(token * query_width + i) * 0.09f);
        for (std::size_t i = 0; i < kv_width; ++i) {
            fused_keys[token * kv_width + i] = std::cos(static_cast<float>(token * kv_width + i) * 0.11f);
            fused_values[token * kv_width + i] = std::sin(static_cast<float>(token * kv_width + i) * 0.07f);
        }
        fused_reference.append(0, token,
            std::span<const float>(fused_keys).subspan(token * kv_width, kv_width),
            std::span<const float>(fused_values).subspan(token * kv_width, kv_width));
    }
    std::vector<float> expected_fused(fused_tokens * query_width);
    for (std::size_t token = 0; token < fused_tokens; ++token) {
        std::vector<float> attended(query_width);
        fused_reference.attend(0, token,
            std::span<const float>(fused_queries).subspan(token * query_width, query_width), attended);
        auto expected = ynix_ai_engine::cpu_matvec(projection, weight_bytes, attended);
        auto residual = std::span<const float>(ffn_residual).subspan(token * query_width, query_width);
        for (std::size_t i = 0; i < query_width; ++i) expected[i] += residual[i];
        auto normalized = expected;
        ynix_ai_engine::cpu_rms_norm(normalized, ffn_norm, 1e-6f);
        auto gate = ynix_ai_engine::cpu_matvec(gate_tensor, gate_weights, normalized);
        auto up = ynix_ai_engine::cpu_matvec(up_tensor, up_weights, normalized);
        ynix_ai_engine::cpu_silu(gate);
        for (std::size_t i = 0; i < intermediate_width; ++i) gate[i] *= up[i];
        const auto down = ynix_ai_engine::cpu_matvec(down_tensor, down_weights, gate);
        for (std::size_t i = 0; i < query_width; ++i)
            expected_fused[token * query_width + i] = expected[i] + down[i];
    }
    const auto fused = backend->try_attention_output_batch(
        0, 0, 8, fused_tokens, query_heads, kv_heads, head_dimension,
        fused_queries, fused_keys, fused_values, projection, weight_bytes, &ffn);
    require(fused.has_value(), "Vulkan batched attention+MLP path did not execute");
    require(fused->size() == expected_fused.size(), "Vulkan batched attention+MLP returned the wrong shape");
    for (std::size_t i = 0; i < expected_fused.size(); ++i)
        near((*fused)[i], expected_fused[i], 5e-4f,
             "Vulkan batched attention+MLP differs from the CPU reference");
    require(backend->queue_submission_count() == 1 && backend->fence_wait_count() == 1,
            "Vulkan batched attention+MLP must use one queue submission and fence");
}

void test_vulkan_fused_qkv_attention() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan fused QKV-attention test skipped: " << error.what() << '\n';
        return;
    }

    constexpr std::size_t query_heads = 2, kv_heads = 1, head_dimension = 4;
    constexpr std::size_t input_width = 256, query_width = 8, kv_width = 4, output_width = 256;
    auto make_weights = [](std::size_t count, float scale, std::size_t phase) {
        std::vector<float> values(count);
        for (std::size_t i = 0; i < count; ++i)
            values[i] = std::sin(static_cast<float>(i + phase) * 0.37f) * scale;
        return values;
    };
    auto to_bytes = [](const std::vector<float>& values) {
        std::vector<std::byte> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    };
    const ynix_ai_engine::TensorInfo q_tensor{"q", {input_width, query_width}, 0, 0};
    const ynix_ai_engine::TensorInfo k_tensor{"k", {input_width, kv_width}, 0, 0};
    const ynix_ai_engine::TensorInfo v_tensor{"v", {input_width, kv_width}, 0, 0};
    const ynix_ai_engine::TensorInfo o_tensor{"o", {query_width, output_width}, 0, 0};
    const auto q_weights = to_bytes(make_weights(input_width * query_width, 0.23f, 0));
    const auto k_weights = to_bytes(make_weights(input_width * kv_width, 0.19f, 9));
    const auto v_weights = to_bytes(make_weights(input_width * kv_width, 0.17f, 17));
    const auto o_weights = to_bytes(make_weights(query_width * output_width, 0.21f, 31));
    const std::array<ynix_ai_engine::VulkanMatVecRequest, 3> requests{{
        {&q_tensor, q_weights}, {&k_tensor, k_weights}, {&v_tensor, v_weights}}};
    const auto q_bias = make_weights(query_width, 0.04f, 2);
    const auto k_bias = make_weights(kv_width, 0.03f, 5);
    const auto v_bias = make_weights(kv_width, 0.02f, 7);
    const auto q_norm = make_weights(head_dimension, 0.1f, 4);
    const auto k_norm = make_weights(head_dimension, 0.1f, 8);
    ynix_ai_engine::CpuKvCache reference(1, 8, query_heads, kv_heads, head_dimension);

    backend->reset_submission_counters();
    for (std::size_t position = 0; position < 2; ++position) {
        auto input = make_weights(input_width, 0.5f, position * 13 + 3);
        auto q = ynix_ai_engine::cpu_matvec(q_tensor, q_weights, input);
        auto k = ynix_ai_engine::cpu_matvec(k_tensor, k_weights, input);
        auto v = ynix_ai_engine::cpu_matvec(v_tensor, v_weights, input);
        for (std::size_t i = 0; i < q.size(); ++i) q[i] += q_bias[i];
        for (std::size_t i = 0; i < k.size(); ++i) k[i] += k_bias[i];
        for (std::size_t i = 0; i < v.size(); ++i) v[i] += v_bias[i];
        for (std::size_t head = 0; head < query_heads; ++head)
            ynix_ai_engine::cpu_rms_norm(std::span<float>(q).subspan(head * head_dimension, head_dimension),
                                         q_norm, 1e-6f);
        ynix_ai_engine::cpu_rms_norm(k, k_norm, 1e-6f);
        ynix_ai_engine::cpu_rope(q, query_heads, head_dimension, position, 10000.0f);
        ynix_ai_engine::cpu_rope(k, kv_heads, head_dimension, position, 10000.0f);
        reference.append(0, position, k, v);
        std::vector<float> attended(query_width);
        reference.attend(0, position, q, attended);
        const auto expected = ynix_ai_engine::cpu_matvec(o_tensor, o_weights, attended);

        const auto actual = backend->try_qkv_attention_output(
            0, position, 8, 1, query_heads, kv_heads, head_dimension, 1e-6f, 10000.0f,
            requests, input, q_norm, k_norm, q_bias, k_bias, v_bias, o_tensor, o_weights);
        require(actual.has_value(), "Vulkan fused QKV-attention did not execute");
        require(actual->output.size() == output_width && actual->key.size() == kv_width &&
                actual->value.size() == kv_width, "Vulkan fused QKV-attention returned wrong widths");
        for (std::size_t i = 0; i < output_width; ++i)
            near(actual->output[i], expected[i], 3e-4f, "fused QKV-attention differs from CPU reference");
        for (std::size_t i = 0; i < kv_width; ++i) {
            near(actual->key[i], k[i], 2e-5f, "fused QKV key transform differs from CPU RoPE/QK norm");
            near(actual->value[i], v[i], 2e-5f, "fused QKV value bias differs from CPU reference");
        }
    }
    require(backend->queue_submission_count() == 2 && backend->fence_wait_count() == 2,
            "fused QKV-attention must complete in one queue submission per decode token");
    require(backend->weight_upload_submission_count() == 1,
            "fused QKV-attention did not combine cold weight uploads");

    constexpr std::size_t intermediate_width = 5;
    const ynix_ai_engine::TensorInfo gate_tensor{"gate", {output_width, intermediate_width}, 0, 0};
    const ynix_ai_engine::TensorInfo up_tensor{"up", {output_width, intermediate_width}, 0, 0};
    const ynix_ai_engine::TensorInfo down_tensor{"down", {intermediate_width, output_width}, 0, 0};
    const auto gate_weights = to_bytes(make_weights(output_width * intermediate_width, 0.16f, 41));
    const auto up_weights = to_bytes(make_weights(output_width * intermediate_width, 0.14f, 49));
    const auto down_weights = to_bytes(make_weights(intermediate_width * output_width, 0.18f, 57));
    const std::array<ynix_ai_engine::VulkanMatVecRequest, 3> ffn_requests{{
        {&gate_tensor, gate_weights}, {&up_tensor, up_weights}, {&down_tensor, down_weights}}};
    const auto residual = make_weights(output_width, 0.3f, 61);
    const auto ffn_norm = make_weights(output_width, 0.12f, 67);
    const ynix_ai_engine::VulkanFfnRequest ffn{residual, ffn_norm, ffn_requests};
    auto input = make_weights(input_width, 0.45f, 73);
    auto q = ynix_ai_engine::cpu_matvec(q_tensor, q_weights, input);
    auto k = ynix_ai_engine::cpu_matvec(k_tensor, k_weights, input);
    auto v = ynix_ai_engine::cpu_matvec(v_tensor, v_weights, input);
    for (std::size_t i = 0; i < q.size(); ++i) q[i] += q_bias[i];
    for (std::size_t i = 0; i < k.size(); ++i) k[i] += k_bias[i];
    for (std::size_t i = 0; i < v.size(); ++i) v[i] += v_bias[i];
    for (std::size_t head = 0; head < query_heads; ++head)
        ynix_ai_engine::cpu_rms_norm(std::span<float>(q).subspan(head * head_dimension, head_dimension),
                                     q_norm, 1e-6f);
    ynix_ai_engine::cpu_rms_norm(k, k_norm, 1e-6f);
    ynix_ai_engine::cpu_rope(q, query_heads, head_dimension, 0, 10000.0f);
    ynix_ai_engine::cpu_rope(k, kv_heads, head_dimension, 0, 10000.0f);
    ynix_ai_engine::CpuKvCache ffn_reference(1, 8, query_heads, kv_heads, head_dimension);
    ffn_reference.append(0, 0, k, v);
    std::vector<float> attended(query_width);
    ffn_reference.attend(0, 0, q, attended);
    auto expected = ynix_ai_engine::cpu_matvec(o_tensor, o_weights, attended);
    for (std::size_t i = 0; i < output_width; ++i) expected[i] += residual[i];
    auto normalized_ffn = expected;
    ynix_ai_engine::cpu_rms_norm(normalized_ffn, ffn_norm, 1e-6f);
    auto gate = ynix_ai_engine::cpu_matvec(gate_tensor, gate_weights, normalized_ffn);
    auto up = ynix_ai_engine::cpu_matvec(up_tensor, up_weights, normalized_ffn);
    ynix_ai_engine::cpu_silu(gate);
    for (std::size_t i = 0; i < intermediate_width; ++i) gate[i] *= up[i];
    const auto down = ynix_ai_engine::cpu_matvec(down_tensor, down_weights, gate);
    for (std::size_t i = 0; i < output_width; ++i) expected[i] += down[i];

    backend->reset_kv_cache();
    backend->reset_submission_counters();
    const auto full_layer = backend->try_qkv_attention_output(
        0, 0, 8, 1, query_heads, kv_heads, head_dimension, 1e-6f, 10000.0f,
        requests, input, q_norm, k_norm, q_bias, k_bias, v_bias, o_tensor, o_weights, &ffn);
    require(full_layer.has_value(), "Vulkan full attention+MLP layer did not execute");
    require(full_layer->output.size() == output_width,
            "Vulkan full attention+MLP layer returned the wrong hidden width");
    for (std::size_t i = 0; i < output_width; ++i) {
        if (std::abs(full_layer->output[i] - expected[i]) > 5e-4f)
            throw std::runtime_error("Vulkan full attention+MLP layer differs at " + std::to_string(i) +
                ": GPU=" + std::to_string(full_layer->output[i]) + ", CPU=" + std::to_string(expected[i]));
    }
    require(backend->queue_submission_count() == 1 && backend->fence_wait_count() == 1,
            "Vulkan full attention+MLP layer must use one queue submission and fence");

    constexpr std::size_t batch_tokens = 3;
    backend->reset_kv_cache();
    backend->reset_submission_counters();
    std::vector<float> batch_inputs(batch_tokens * input_width);
    std::vector<float> batch_residuals(batch_tokens * output_width);
    std::vector<float> expected_attention_batch(batch_tokens * output_width);
    std::vector<float> expected_batch(batch_tokens * output_width);
    std::vector<float> expected_keys(batch_tokens * kv_width);
    std::vector<float> expected_values(batch_tokens * kv_width);
    ynix_ai_engine::CpuKvCache batch_reference(1, 8, query_heads, kv_heads, head_dimension);
    for (std::size_t token = 0; token < batch_tokens; ++token) {
        const auto token_input = make_weights(input_width, 0.41f, 83 + token * 11);
        std::copy(token_input.begin(), token_input.end(),
                  batch_inputs.begin() + static_cast<std::ptrdiff_t>(token * input_width));
        const auto token_residual = make_weights(output_width, 0.23f, 97 + token * 7);
        std::copy(token_residual.begin(), token_residual.end(),
                  batch_residuals.begin() + static_cast<std::ptrdiff_t>(token * output_width));

        auto token_q = ynix_ai_engine::cpu_matvec(q_tensor, q_weights, token_input);
        auto token_k = ynix_ai_engine::cpu_matvec(k_tensor, k_weights, token_input);
        auto token_v = ynix_ai_engine::cpu_matvec(v_tensor, v_weights, token_input);
        for (std::size_t i = 0; i < token_q.size(); ++i) token_q[i] += q_bias[i];
        for (std::size_t i = 0; i < token_k.size(); ++i) token_k[i] += k_bias[i];
        for (std::size_t i = 0; i < token_v.size(); ++i) token_v[i] += v_bias[i];
        for (std::size_t head = 0; head < query_heads; ++head)
            ynix_ai_engine::cpu_rms_norm(
                std::span<float>(token_q).subspan(head * head_dimension, head_dimension), q_norm, 1e-6f);
        ynix_ai_engine::cpu_rms_norm(token_k, k_norm, 1e-6f);
        ynix_ai_engine::cpu_rope(token_q, query_heads, head_dimension, token, 10000.0f);
        ynix_ai_engine::cpu_rope(token_k, kv_heads, head_dimension, token, 10000.0f);
        std::copy(token_k.begin(), token_k.end(),
                  expected_keys.begin() + static_cast<std::ptrdiff_t>(token * kv_width));
        std::copy(token_v.begin(), token_v.end(),
                  expected_values.begin() + static_cast<std::ptrdiff_t>(token * kv_width));
        batch_reference.append(0, token, token_k, token_v);
        std::vector<float> token_attended(query_width);
        batch_reference.attend(0, token, token_q, token_attended);
        auto token_expected = ynix_ai_engine::cpu_matvec(o_tensor, o_weights, token_attended);
        std::copy(token_expected.begin(), token_expected.end(),
                  expected_attention_batch.begin() + static_cast<std::ptrdiff_t>(token * output_width));
        for (std::size_t i = 0; i < output_width; ++i) token_expected[i] += token_residual[i];
        auto token_normalized = token_expected;
        ynix_ai_engine::cpu_rms_norm(token_normalized, ffn_norm, 1e-6f);
        auto token_gate = ynix_ai_engine::cpu_matvec(gate_tensor, gate_weights, token_normalized);
        auto token_up = ynix_ai_engine::cpu_matvec(up_tensor, up_weights, token_normalized);
        ynix_ai_engine::cpu_silu(token_gate);
        for (std::size_t i = 0; i < intermediate_width; ++i) token_gate[i] *= token_up[i];
        const auto token_down = ynix_ai_engine::cpu_matvec(down_tensor, down_weights, token_gate);
        for (std::size_t i = 0; i < output_width; ++i)
            expected_batch[token * output_width + i] = token_expected[i] + token_down[i];
    }
    const auto attention_batch = backend->try_qkv_attention_output(
        0, 0, 8, batch_tokens, query_heads, kv_heads, head_dimension, 1e-6f, 10000.0f,
        requests, batch_inputs, q_norm, k_norm, q_bias, k_bias, v_bias, o_tensor, o_weights);
    require(attention_batch.has_value(), "Vulkan batched QKV-attention path did not execute");
    for (std::size_t i = 0; i < expected_keys.size(); ++i) {
        near(attention_batch->key[i], expected_keys[i], 2e-5f,
             "Vulkan batched QKV key transform differs from CPU reference");
        near(attention_batch->value[i], expected_values[i], 2e-5f,
             "Vulkan batched QKV value transform differs from CPU reference");
    }
    for (std::size_t i = 0; i < expected_attention_batch.size(); ++i)
        near(attention_batch->output[i], expected_attention_batch[i], 5e-4f,
             "Vulkan batched QKV-attention differs from CPU reference");
    backend->reset_kv_cache();
    backend->reset_submission_counters();
    const ynix_ai_engine::VulkanFfnRequest batch_ffn{batch_residuals, ffn_norm, ffn_requests};
    const auto fused_batch = backend->try_qkv_attention_output(
        0, 0, 8, batch_tokens, query_heads, kv_heads, head_dimension, 1e-6f, 10000.0f,
        requests, batch_inputs, q_norm, k_norm, q_bias, k_bias, v_bias, o_tensor, o_weights, &batch_ffn);
    require(fused_batch.has_value(), "Vulkan batched QKV-attention+MLP path did not execute");
    require(fused_batch->output.size() == expected_batch.size() &&
            fused_batch->key.size() == expected_keys.size() && fused_batch->value.size() == expected_values.size(),
            "Vulkan batched QKV-attention+MLP returned the wrong shape");
    for (std::size_t i = 0; i < expected_batch.size(); ++i)
        near(fused_batch->output[i], expected_batch[i], 7e-4f,
             "Vulkan batched QKV-attention+MLP differs from CPU reference");
    for (std::size_t i = 0; i < expected_keys.size(); ++i) {
        near(fused_batch->key[i], expected_keys[i], 2e-5f,
             "Vulkan batched QKV key transform differs from CPU reference");
        near(fused_batch->value[i], expected_values[i], 2e-5f,
             "Vulkan batched QKV value transform differs from CPU reference");
    }
    require(backend->queue_submission_count() == 1 && backend->fence_wait_count() == 1,
            "Vulkan batched QKV-attention+MLP must use one queue submission and fence");
    backend->reset_kv_cache();
    constexpr std::size_t boundary_tokens = 513;
    std::vector<float> boundary_queries(boundary_tokens * query_width);
    std::vector<float> boundary_keys(boundary_tokens * kv_width);
    std::vector<float> boundary_values(boundary_tokens * kv_width);
    std::vector<float> boundary_residuals(boundary_tokens * output_width);
    for (std::size_t i = 0; i < boundary_queries.size(); ++i)
        boundary_queries[i] = std::sin(static_cast<float>(i) * 0.013f);
    for (std::size_t i = 0; i < boundary_keys.size(); ++i) {
        boundary_keys[i] = std::cos(static_cast<float>(i) * 0.017f);
        boundary_values[i] = std::sin(static_cast<float>(i) * 0.019f) * 0.5f;
    }
    for (std::size_t i = 0; i < boundary_residuals.size(); ++i)
        boundary_residuals[i] = std::cos(static_cast<float>(i) * 0.021f) * 0.2f;
    ynix_ai_engine::CpuKvCache boundary_reference(1, boundary_tokens, query_heads, kv_heads, head_dimension);
    for (std::size_t token = 0; token < boundary_tokens; ++token)
        boundary_reference.append(0, token,
            std::span<const float>(boundary_keys).subspan(token * kv_width, kv_width),
            std::span<const float>(boundary_values).subspan(token * kv_width, kv_width));
    for (const auto [position, count] : {std::pair<std::size_t, std::size_t>{0, 512}, {512, 1}}) {
        const auto output = backend->try_attention_output_batch(
            0, position, boundary_tokens, count, query_heads, kv_heads, head_dimension,
            std::span<const float>(boundary_queries).subspan(position * query_width, count * query_width),
            std::span<const float>(boundary_keys).subspan(position * kv_width, count * kv_width),
            std::span<const float>(boundary_values).subspan(position * kv_width, count * kv_width),
            o_tensor, o_weights);
        require(output.has_value(), "Vulkan attention+projection failed without the MLP across 512 tokens");
        for (std::size_t token = 0; token < count; ++token) {
            const auto absolute = position + token;
            std::vector<float> attended(query_width);
            boundary_reference.attend(0, absolute,
                std::span<const float>(boundary_queries).subspan(absolute * query_width, query_width), attended);
            const auto expected = ynix_ai_engine::cpu_matvec(o_tensor, o_weights, attended);
            for (std::size_t i = 0; i < output_width; ++i)
                near((*output)[token * output_width + i], expected[i], 2e-4f,
                     "Vulkan attention+projection differs before fused MLP at 512-token boundary");
        }
    }
    backend->reset_kv_cache();
    for (const auto [position, count] : {std::pair<std::size_t, std::size_t>{0, 512}, {512, 1}}) {
        const auto residual_chunk = std::span<const float>(boundary_residuals).subspan(
            position * output_width, count * output_width);
        const ynix_ai_engine::VulkanFfnRequest boundary_ffn{residual_chunk, ffn_norm, ffn_requests, 1e-6f};
        const auto output = backend->try_attention_output_batch(
            0, position, boundary_tokens, count, query_heads, kv_heads, head_dimension,
            std::span<const float>(boundary_queries).subspan(position * query_width, count * query_width),
            std::span<const float>(boundary_keys).subspan(position * kv_width, count * kv_width),
            std::span<const float>(boundary_values).subspan(position * kv_width, count * kv_width),
            o_tensor, o_weights, &boundary_ffn);
        const auto failure_message = "Vulkan fused attention+MLP failed at position " + std::to_string(position);
        require(output.has_value(), failure_message.c_str());
        for (std::size_t token = 0; token < count; ++token) {
            const auto absolute = position + token;
            std::vector<float> attended(query_width);
            boundary_reference.attend(0, absolute,
                std::span<const float>(boundary_queries).subspan(absolute * query_width, query_width), attended);
            auto expected = ynix_ai_engine::cpu_matvec(o_tensor, o_weights, attended);
            const auto residual = std::span<const float>(boundary_residuals).subspan(
                absolute * output_width, output_width);
            for (std::size_t i = 0; i < output_width; ++i) expected[i] += residual[i];
            auto normalized = expected;
            ynix_ai_engine::cpu_rms_norm(normalized, ffn_norm, 1e-6f);
            auto gate = ynix_ai_engine::cpu_matvec(gate_tensor, gate_weights, normalized);
            auto up = ynix_ai_engine::cpu_matvec(up_tensor, up_weights, normalized);
            ynix_ai_engine::cpu_silu(gate);
            for (std::size_t i = 0; i < intermediate_width; ++i) gate[i] *= up[i];
            const auto down = ynix_ai_engine::cpu_matvec(down_tensor, down_weights, gate);
            for (std::size_t i = 0; i < output_width; ++i) {
                const auto mismatch = "Vulkan fused attention+MLP differs at position " +
                    std::to_string(absolute) + ", value " + std::to_string(i);
                near((*output)[token * output_width + i], expected[i] + down[i], 7e-4f,
                     mismatch.c_str());
            }
        }
    }
}

void test_vulkan_qwen_decode_chain() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan Qwen decode-chain test skipped: " << error.what() << '\n';
        return;
    }

    constexpr std::size_t hidden = 4, intermediate = 5, query_heads = 2, kv_heads = 1, head_dim = 2;
    struct Layer {
        std::array<ynix_ai_engine::TensorInfo, 7> tensors;
        std::array<std::vector<std::byte>, 7> weights;
        std::vector<float> attention_norm;
        std::vector<float> ffn_norm;
    };
    auto make_weights = [](std::size_t count, std::size_t seed) {
        std::vector<float> values(count);
        for (std::size_t i = 0; i < count; ++i)
            values[i] = static_cast<float>(static_cast<int>((i * 7 + seed * 3) % 17) - 8) * 0.025f;
        std::vector<std::byte> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    };
    std::array<Layer, 36> layers;
    std::array<ynix_ai_engine::VulkanDecodeLayerRequest, 36> requests{};
    for (std::size_t index = 0; index < layers.size(); ++index) {
        auto& layer = layers[index];
        const auto prefix = "pair" + std::to_string(index) + ".";
        layer.tensors = {{
            {prefix + "q", {hidden, hidden}, 0, 0},
            {prefix + "k", {hidden, kv_heads * head_dim}, 0, 0},
            {prefix + "v", {hidden, kv_heads * head_dim}, 0, 0},
            {prefix + "o", {hidden, hidden}, 0, 0},
            {prefix + "gate", {hidden, intermediate}, 0, 0},
            {prefix + "up", {hidden, intermediate}, 0, 0},
            {prefix + "down", {intermediate, hidden}, 0, 0}}};
        const std::array<std::size_t, 7> counts{
            hidden * hidden, hidden * kv_heads * head_dim, hidden * kv_heads * head_dim,
            hidden * hidden, hidden * intermediate, hidden * intermediate, intermediate * hidden};
        for (std::size_t projection = 0; projection < counts.size(); ++projection)
            layer.weights[projection] = make_weights(counts[projection], index * 11 + projection);
        layer.attention_norm = {0.91f, 1.07f, 0.96f, 1.03f};
        layer.ffn_norm = {1.04f, 0.95f, 1.08f, 0.93f};
        auto& request = requests[index];
        request.layer = index;
        request.attention_norm = layer.attention_norm;
        request.ffn_norm = layer.ffn_norm;
        for (std::size_t projection = 0; projection < 3; ++projection)
            request.qkv_projections[projection] = {&layer.tensors[projection], layer.weights[projection]};
        request.output_projection = &layer.tensors[3];
        request.output_weights = layer.weights[3];
        for (std::size_t projection = 0; projection < 3; ++projection)
            request.ffn_projections[projection] = {&layer.tensors[projection + 4], layer.weights[projection + 4]};
    }

    std::vector<float> expected_hidden{0.25f, -0.5f, 0.75f, 0.125f};
    const auto first_residual = expected_hidden;
    auto first_normalized = expected_hidden;
    ynix_ai_engine::cpu_rms_norm(first_normalized, layers[0].attention_norm, 1e-6f);
    std::vector<ynix_ai_engine::CpuKvCache> references;
    references.reserve(layers.size());
    for (std::size_t layer = 0; layer < layers.size(); ++layer)
        references.emplace_back(1, 8, query_heads, kv_heads, head_dim);
    std::array<std::vector<float>, 36> expected_keys;
    std::array<std::vector<float>, 36> expected_values;
    for (std::size_t index = 0; index < layers.size(); ++index) {
        const auto& layer = layers[index];
        auto normalized = index == 0 ? first_normalized : expected_hidden;
        if (index != 0) ynix_ai_engine::cpu_rms_norm(normalized, layer.attention_norm, 1e-6f);
        auto query = ynix_ai_engine::cpu_matvec(layer.tensors[0], layer.weights[0], normalized);
        auto key = ynix_ai_engine::cpu_matvec(layer.tensors[1], layer.weights[1], normalized);
        auto value = ynix_ai_engine::cpu_matvec(layer.tensors[2], layer.weights[2], normalized);
        ynix_ai_engine::cpu_rope(query, query_heads, head_dim, 0, 10000.0f);
        ynix_ai_engine::cpu_rope(key, kv_heads, head_dim, 0, 10000.0f);
        expected_keys[index] = key;
        expected_values[index] = value;
        references[index].append(0, 0, key, value);
        std::vector<float> attended(hidden);
        references[index].attend(0, 0, query, attended);
        auto attention = ynix_ai_engine::cpu_matvec(layer.tensors[3], layer.weights[3], attended);
        const auto residual = expected_hidden;
        for (std::size_t i = 0; i < hidden; ++i) expected_hidden[i] = residual[i] + attention[i];
        auto ffn_input = expected_hidden;
        ynix_ai_engine::cpu_rms_norm(ffn_input, layer.ffn_norm, 1e-6f);
        auto gate = ynix_ai_engine::cpu_matvec(layer.tensors[4], layer.weights[4], ffn_input);
        auto up = ynix_ai_engine::cpu_matvec(layer.tensors[5], layer.weights[5], ffn_input);
        ynix_ai_engine::cpu_silu(gate);
        for (std::size_t i = 0; i < intermediate; ++i) gate[i] *= up[i];
        const auto down = ynix_ai_engine::cpu_matvec(layer.tensors[6], layer.weights[6], gate);
        for (std::size_t i = 0; i < hidden; ++i) expected_hidden[i] += down[i];
    }

    const ynix_ai_engine::TensorInfo head_tensor{"pair_head", {hidden, 7}, 0, 0};
    const auto head_weights = make_weights(hidden * 7, 101);
    const ynix_ai_engine::VulkanMatVecRequest head_projection{&head_tensor, head_weights};
    const std::vector<float> output_norm{0.97f, 1.05f, 0.92f, 1.08f};
    auto normalized_logits = expected_hidden;
    ynix_ai_engine::cpu_rms_norm(normalized_logits, output_norm, 1e-6f);
    const auto expected_logits = ynix_ai_engine::cpu_matvec(head_tensor, head_weights, normalized_logits);

    backend->reset_submission_counters();
    const auto actual = backend->try_qwen_decode_chain(0, 8, query_heads, kv_heads, head_dim,
        1e-6f, 10000.0f, first_residual, requests, true, output_norm, &head_projection);
    require(actual.has_value(), "Vulkan Qwen decode chain did not execute");
    require(actual->output.size() == hidden, "Vulkan Qwen decode chain returned the wrong hidden width");
    require(actual->logits.size() == expected_logits.size(), "Vulkan Qwen decode chain returned wrong logits width");
    for (std::size_t i = 0; i < hidden; ++i)
        near(actual->output[i], expected_hidden[i], 6e-4f,
             "Vulkan Qwen decode chain differs from sequential CPU reference");
    for (std::size_t i = 0; i < expected_logits.size(); ++i)
        near(actual->logits[i], expected_logits[i], 7e-4f,
             "Vulkan Qwen decode chain logits differ from CPU reference");
    for (std::size_t i = 0; i < kv_heads * head_dim; ++i) {
        for (std::size_t layer = 0; layer < layers.size(); ++layer) {
            near(actual->keys[layer][i], expected_keys[layer][i], 3e-5f,
                 "Vulkan chain key differs from CPU reference");
            near(actual->values[layer][i], expected_values[layer][i], 3e-5f,
                 "Vulkan chain value differs from CPU reference");
        }
    }
    require(backend->queue_submission_count() == 1 && backend->fence_wait_count() == 1,
            "Vulkan Qwen decode chain must use one queue submission and fence");
}

void test_vulkan_scalar_weight_types() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan scalar GEMV test skipped: " << error.what() << '\n';
        return;
    }

    const std::array<float, 4> input{1.0f, 2.0f, -1.0f, 0.5f};
    const std::array<float, 12> values{1, 2, 3, 4, -1, 0.5f, 2, 3, 4, -2, 1, 0.25f};
    const std::array<std::uint16_t, 12> half_bits{
        0x3c00, 0x4000, 0x4200, 0x4400, 0xbc00, 0x3800,
        0x4000, 0x4200, 0x4400, 0xc000, 0x3c00, 0x3400};
    const std::array<std::uint16_t, 12> bfloat_bits{
        0x3f80, 0x4000, 0x4040, 0x4080, 0xbf80, 0x3f00,
        0x4000, 0x4040, 0x4080, 0xc000, 0x3f80, 0x3e80};
    std::vector<std::vector<std::byte>> scalar_weights;
    scalar_weights.reserve(3);
    for (const std::uint32_t type : {0u, 1u, 30u}) {
        scalar_weights.emplace_back(values.size() * (type == 0 ? 4 : 2));
        auto& weights = scalar_weights.back();
        if (type == 0) std::memcpy(weights.data(), values.data(), weights.size());
        else {
            const auto& bits = type == 1 ? half_bits : bfloat_bits;
            std::memcpy(weights.data(), bits.data(), weights.size());
        }
        const ynix_ai_engine::TensorInfo tensor{"gpu_scalar", {4, 3}, type, 0};
        const auto expected = ynix_ai_engine::cpu_matvec(tensor, weights, input);
        const auto actual = backend->try_matvec(tensor, weights, input);
        require(actual.has_value(), "Vulkan scalar-weight GEMV did not execute");
        require(actual->size() == expected.size(), "Vulkan scalar-weight GEMV returned wrong width");
        for (std::size_t i = 0; i < expected.size(); ++i)
            near((*actual)[i], expected[i], 1e-5f, "Vulkan scalar-weight GEMV differs from CPU reference");
    }
}

void test_vulkan_fused_swiglu() {
    std::unique_ptr<ynix_ai_engine::VulkanBackend> backend;
    try { backend = std::make_unique<ynix_ai_engine::VulkanBackend>(); }
    catch (const std::exception& error) {
        std::cout << "Vulkan fused MLP test skipped: " << error.what() << '\n';
        return;
    }
    constexpr std::size_t width = 256;
    constexpr std::size_t rows = 256;
    constexpr std::size_t block_bytes = 144;
    const auto make_weights = [](std::size_t row_count, std::uint16_t scale_bits, std::uint8_t quant) {
        std::vector<std::byte> weights(row_count * block_bytes, std::byte{0});
        for (std::size_t row = 0; row < row_count; ++row) {
            auto* block = weights.data() + row * block_bytes;
            block[0] = static_cast<std::byte>(scale_bits & 0xffu);
            block[1] = static_cast<std::byte>(scale_bits >> 8u);
            for (std::size_t i = 4; i < 12; ++i) block[i] = std::byte{1};
            const auto packed = static_cast<std::uint8_t>(quant | (quant << 4u));
            for (std::size_t i = 16; i < block_bytes; ++i) block[i] = static_cast<std::byte>(packed);
        }
        return weights;
    };
    const auto gate_weights = make_weights(rows, 0x1c00, 1); // 1/256 * q1
    const auto up_weights = make_weights(rows, 0x1800, 2);   // 1/512 * q2 = 1/256
    const auto down_weights = make_weights(width, 0x1c00, 1);
    const ynix_ai_engine::TensorInfo gate{"fused_gate", {width, rows}, 12, 0};
    const ynix_ai_engine::TensorInfo up{"fused_up", {width, rows}, 12, 0};
    const ynix_ai_engine::TensorInfo down{"fused_down", {rows, width}, 12, 0};
    std::array<float, width> ones{};
    ones.fill(1.0f);
    const auto actual = backend->try_swiglu_down(gate, gate_weights, up, up_weights,
                                                  down, down_weights, ones);
    require(actual.has_value(), "Vulkan fused SwiGLU path did not execute");
    require(actual->size() == width, "Vulkan fused SwiGLU returned wrong output width");

    auto gate_reference = ynix_ai_engine::cpu_matvec(gate, gate_weights, ones);
    auto up_reference = ynix_ai_engine::cpu_matvec(up, up_weights, ones);
    ynix_ai_engine::cpu_silu(gate_reference);
    for (std::size_t i = 0; i < gate_reference.size(); ++i) gate_reference[i] *= up_reference[i];
    const auto expected = ynix_ai_engine::cpu_matvec(down, down_weights, gate_reference);
    for (std::size_t i = 0; i < actual->size(); ++i)
        near((*actual)[i], expected[i], 2e-4f, "fused Vulkan SwiGLU differs from CPU reference");

    constexpr std::size_t token_count = 3;
    std::vector<float> token_inputs(token_count * width);
    for (std::size_t token = 0; token < token_count; ++token)
        std::fill_n(token_inputs.begin() + static_cast<std::ptrdiff_t>(token * width), width,
                    static_cast<float>(token + 1));
    const auto token_outputs = backend->try_swiglu_down(
        gate, gate_weights, up, up_weights, down, down_weights, token_inputs, token_count);
    require(token_outputs.has_value() && token_outputs->size() == token_count * width,
            "Vulkan token-batched fused SwiGLU returned wrong shape");
    for (std::size_t token = 0; token < token_count; ++token) {
        const auto token_input = std::span<const float>(token_inputs).subspan(token * width, width);
        auto token_gate = ynix_ai_engine::cpu_matvec(gate, gate_weights, token_input);
        const auto token_up = ynix_ai_engine::cpu_matvec(up, up_weights, token_input);
        ynix_ai_engine::cpu_silu(token_gate);
        for (std::size_t i = 0; i < rows; ++i) token_gate[i] *= token_up[i];
        const auto token_expected = ynix_ai_engine::cpu_matvec(down, down_weights, token_gate);
        for (std::size_t i = 0; i < width; ++i)
            near((*token_outputs)[token * width + i], token_expected[i], 2e-4f,
                 "token-batched fused Vulkan SwiGLU differs from CPU reference");
    }

    std::vector<std::byte> up_q6_weights(rows * 210, std::byte{0});
    for (std::size_t row = 0; row < rows; ++row) {
        auto* block = up_q6_weights.data() + row * 210;
        std::fill(block, block + 128, std::byte{0x11});
        std::fill(block + 128, block + 192, std::byte{0xaa});
        std::fill(block + 192, block + 208, std::byte{1});
        block[208] = std::byte{0};
        block[209] = std::byte{0x1c}; // d = 1/256; every decoded quant is +1.
    }
    const ynix_ai_engine::TensorInfo up_q6{"fused_up_q6", {width, rows}, 14, 0};
    const auto mixed_actual = backend->try_swiglu_down(
        gate, gate_weights, up_q6, up_q6_weights, down, down_weights, ones);
    require(mixed_actual.has_value(), "mixed Q4_K/Q6_K fused SwiGLU path did not execute");
    auto mixed_up_reference = ynix_ai_engine::cpu_matvec(up_q6, up_q6_weights, ones);
    auto mixed_gate_reference = ynix_ai_engine::cpu_matvec(gate, gate_weights, ones);
    ynix_ai_engine::cpu_silu(mixed_gate_reference);
    for (std::size_t i = 0; i < mixed_gate_reference.size(); ++i)
        mixed_gate_reference[i] *= mixed_up_reference[i];
    const auto mixed_expected = ynix_ai_engine::cpu_matvec(down, down_weights, mixed_gate_reference);
    for (std::size_t i = 0; i < mixed_actual->size(); ++i)
        near((*mixed_actual)[i], mixed_expected[i], 2e-4f,
             "mixed Q4_K/Q6_K fused SwiGLU differs from CPU reference");
}

void test_cpu_load_fp16_subnormals() {
    const std::array<std::uint16_t, 3> bits{0x0001, 0x0200, 0x8001};
    std::array<std::byte, sizeof(bits)> bytes{};
    std::memcpy(bytes.data(), bits.data(), sizeof(bits));
    const ynix_ai_engine::TensorInfo tensor{"half_subnormal", {3}, 1, 0};
    const auto values = ynix_ai_engine::cpu_load_vector(tensor, bytes);
    near(values[0], std::ldexp(1.0f, -24), 1e-12f, "F16 minimum subnormal was decoded incorrectly");
    near(values[1], std::ldexp(1.0f, -15), 1e-10f, "F16 upper subnormal was decoded incorrectly");
    near(values[2], -std::ldexp(1.0f, -24), 1e-12f, "negative F16 subnormal was decoded incorrectly");
}

void test_transformer_ops() {
    std::array<float, 2> normalized{3, 4};
    const std::array<float, 2> weights{1, 1};
    ynix_ai_engine::cpu_rms_norm(normalized, weights, 1e-6f);
    near(normalized[0], 0.848528f, 1e-5f, "RMSNorm first component incorrect");
    near(normalized[1], 1.131371f, 1e-5f, "RMSNorm second component incorrect");

    std::array<float, 3> softmax{0, 0, 0};
    ynix_ai_engine::cpu_softmax(softmax);
    for (const float value : softmax) near(value, 1.0f / 3.0f, 1e-6f, "softmax normalization incorrect");

    std::array<float, 2> rope{1, 0};
    ynix_ai_engine::cpu_rope(rope, 1, 2, 1, 1.0f);
    near(rope[0], std::cos(1.0f), 1e-6f, "RoPE cosine component incorrect");
    near(rope[1], std::sin(1.0f), 1e-6f, "RoPE sine component incorrect");

    std::vector<float> multi_head_rope(4 * 8);
    for (std::size_t i = 0; i < multi_head_rope.size(); ++i)
        multi_head_rope[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.125f;
    auto rope_reference = multi_head_rope;
    constexpr std::size_t heads = 4;
    constexpr std::size_t dimension = 8;
    constexpr std::uint64_t position = 123;
    constexpr float base = 1000000.0f;
    for (std::size_t head = 0; head < heads; ++head) {
        const auto offset = head * dimension;
        for (std::size_t pair = 0; pair < dimension / 2; ++pair) {
            const float exponent = static_cast<float>(2 * pair) / static_cast<float>(dimension);
            const float angle = static_cast<float>(position) / std::pow(base, exponent);
            const float cosine = std::cos(angle), sine = std::sin(angle);
            const float first = rope_reference[offset + pair];
            const float second = rope_reference[offset + pair + dimension / 2];
            rope_reference[offset + pair] = first * cosine - second * sine;
            rope_reference[offset + pair + dimension / 2] = first * sine + second * cosine;
        }
    }
    ynix_ai_engine::cpu_rope(multi_head_rope, heads, dimension, position, base);
    require(multi_head_rope == rope_reference, "multi-head RoPE optimization changed numeric results");
}

void test_sampler_options_and_seed() {
    using ynix_ai_engine::GenerationOptions;
    using ynix_ai_engine::detail::choose_token;
    const std::array<float, 4> logits{0.0f, 1.0f, 2.0f, 3.0f};
    GenerationOptions options;
    std::mt19937_64 random(1);
    require(choose_token(logits, options, random) == 3, "greedy sampler did not select the highest logit");

    options.temperature = 1.0f;
    options.top_k = 1;
    options.top_p = 0.1f;
    require(choose_token(logits, options, random) == 3, "top_k=1 should select the highest logit");

    options.top_k = 2;
    options.top_p = 1.0f;
    std::mt19937_64 first_random(42), second_random(42), other_random(99);
    bool sampled_second_choice = false;
    bool sampled_top_choice = false;
    bool differs_from_other_seed = false;
    for (int i = 0; i < 128; ++i) {
        const auto first = choose_token(logits, options, first_random);
        const auto repeated = choose_token(logits, options, second_random);
        const auto different = choose_token(logits, options, other_random);
        require(first == repeated, "sampler seed did not reproduce the same token sequence");
        require(first >= 2 && first <= 3, "top-k sampler selected a token outside its candidate set");
        sampled_second_choice |= first == 2;
        sampled_top_choice |= first == 3;
        differs_from_other_seed |= first != different;
    }
    require(sampled_second_choice && sampled_top_choice, "top-k sampler did not sample both retained candidates");
    require(differs_from_other_seed, "different seeds produced the same complete sample sequence");

    options.top_k = 0;
    options.top_p = 0.5f;
    const std::array<float, 4> peaked_logits{0.0f, 0.0f, 0.0f, 100.0f};
    for (int i = 0; i < 16; ++i)
        require(choose_token(peaked_logits, options, random) == 3, "top-p did not retain the leading candidate");

    for (const auto invalid : {-1.0f, std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity()}) {
        options.temperature = invalid;
        bool rejected = false;
        try { ynix_ai_engine::detail::validate_generation_options(options); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "sampler accepted invalid temperature");
    }
    options.temperature = 1.0f;
    for (const auto invalid : {0.0f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
        options.top_p = invalid;
        bool rejected = false;
        try { ynix_ai_engine::detail::validate_generation_options(options); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "sampler accepted invalid top_p");
    }
    options.top_p = 1.0f;
    const std::array<float, 2> invalid_logits{0.0f, std::numeric_limits<float>::quiet_NaN()};
    bool rejected_logits = false;
    try { choose_token(invalid_logits, options, random); }
    catch (const std::runtime_error&) { rejected_logits = true; }
    require(rejected_logits, "sampler accepted non-finite logits");
}

void test_gqa_kv_cache() {
    ynix_ai_engine::CpuKvCache cache(1, 4, 2, 1, 2);
    const std::array<float, 4> q{1, 0, 0, 1};
    const std::array<float, 2> k{1, 0};
    const std::array<float, 2> v{5, 6};
    std::array<float, 4> output{};
    cache.append_and_attend(0, 0, q, k, v, output);
    near(output[0], 5, 1e-6f, "GQA single-token attention incorrect");
    near(output[3], 6, 1e-6f, "GQA head sharing incorrect");
    require(cache.context_length(0) == 1, "KV cache length was not advanced");
}

void test_tokenizer_special_tokens() {
    ynix_ai_engine::GgufInfo model;
    model.metadata.emplace_back("tokenizer.ggml.tokens", std::vector<std::string>{"a", "<|im_start|>"});
    model.metadata.emplace_back("tokenizer.ggml.merges", std::vector<std::string>{});
    model.metadata.emplace_back("tokenizer.ggml.token_type", std::vector<std::int64_t>{1, 3});
    const ynix_ai_engine::GgufTokenizer tokenizer(model);
    const auto ids = tokenizer.encode("a<|im_start|>");
    require(ids == std::vector<std::uint32_t>{0, 1}, "tokenizer special-token recognition incorrect");
    require(tokenizer.decode(ids) == "a<|im_start|>", "tokenizer round trip incorrect");
}

void test_tokenizer_utf8_byte_bpe() {
    const std::string mapped_c3 = "\xC3\x83";
    const std::string mapped_a1 = "\xC2\xA1";
    const std::string mapped_a_acute = mapped_c3 + mapped_a1;
    ynix_ai_engine::GgufInfo model;
    model.metadata.emplace_back("tokenizer.ggml.tokens",
        std::vector<std::string>{mapped_c3, mapped_a1, mapped_a_acute});
    model.metadata.emplace_back("tokenizer.ggml.merges", std::vector<std::string>{mapped_c3 + " " + mapped_a1});
    model.metadata.emplace_back("tokenizer.ggml.token_type", std::vector<std::uint64_t>{1, 1, 1});
    const ynix_ai_engine::GgufTokenizer tokenizer(model);
    const auto ids = tokenizer.encode("\xC3\xA1");
    require(ids == std::vector<std::uint32_t>{2}, "UTF-8 byte-level BPE merge incorrect");
    require(tokenizer.decode(ids) == "\xC3\xA1", "UTF-8 byte-level BPE round trip incorrect");
}

std::string test_utf8_codepoint(std::uint32_t codepoint) {
    std::string out;
    if (codepoint <= 0x7f) out.push_back(static_cast<char>(codepoint));
    else if (codepoint <= 0x7ff) {
        out.push_back(static_cast<char>(0xc0 | (codepoint >> 6)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    } else {
        out.push_back(static_cast<char>(0xe0 | (codepoint >> 12)));
        out.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3f)));
        out.push_back(static_cast<char>(0x80 | (codepoint & 0x3f)));
    }
    return out;
}

void test_tokenizer_all_byte_values() {
    std::vector<std::string> vocabulary;
    vocabulary.reserve(256);
    std::uint32_t extra = 0;
    std::string bytes;
    bytes.reserve(256);
    for (std::uint32_t byte = 0; byte < 256; ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        vocabulary.push_back(test_utf8_codepoint(visible ? byte : 256 + extra++));
        bytes.push_back(static_cast<char>(byte));
    }

    ynix_ai_engine::GgufInfo model;
    model.metadata.emplace_back("tokenizer.ggml.tokens", vocabulary);
    model.metadata.emplace_back("tokenizer.ggml.merges", std::vector<std::string>{});
    model.metadata.emplace_back("tokenizer.ggml.token_type", std::vector<std::uint64_t>(256, 1));
    const ynix_ai_engine::GgufTokenizer tokenizer(model);
    const auto ids = tokenizer.encode(bytes);
    require(ids.size() == 256, "byte-level tokenizer changed the number of bytes without merges");
    for (std::uint32_t byte = 0; byte < 256; ++byte)
        require(ids[byte] == byte, "byte-level tokenizer mapped a byte to the wrong vocabulary ID");
    require(tokenizer.decode(ids) == bytes, "byte-level tokenizer did not round-trip all 256 byte values");
    require(tokenizer.encode("").empty(), "empty text should tokenize to an empty ID sequence");

    bool rejected = false;
    try { (void)tokenizer.decode({256}); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected, "tokenizer decode accepted an out-of-range ID");
}

void test_qwen2_pretokenizer_rules() {
    ynix_ai_engine::GgufInfo model;
    model.metadata.emplace_back("tokenizer.ggml.pre", std::string("qwen2"));
    model.metadata.emplace_back("tokenizer.ggml.tokens",
        std::vector<std::string>{"Ġ", "ĠĠ", "ĠĠa", "Ġa", "a", "/", "b", "/b",
                                 "1", "2", "3", "12", "123"});
    model.metadata.emplace_back("tokenizer.ggml.merges", std::vector<std::string>{
        "Ġ Ġ", "ĠĠ a", "Ġ a", "/ b", "1 2", "12 3"});
    model.metadata.emplace_back("tokenizer.ggml.token_type", std::vector<std::uint64_t>(13, 1));
    const ynix_ai_engine::GgufTokenizer tokenizer(model);
    require(tokenizer.encode("   a/b") == std::vector<std::uint32_t>{1, 3, 7},
            "Qwen2 leading-space or punctuation-prefixed letter pretokenization is incorrect");
    require(tokenizer.encode("123") == std::vector<std::uint32_t>{8, 9, 10},
            "Qwen2 must isolate each numeric rune before BPE");
}

void test_chat_template_default_system_message() {
    ynix_ai_engine::GgufInfo model;
    model.metadata.emplace_back("tokenizer.chat_template",
        R"({{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }})");
    const auto prompt = ynix_ai_engine::format_chat_prompt({{"user", "Oi"}}, model);
    require(prompt == "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n"
                      "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n",
            "Qwen default system message from GGUF chat template was not applied");

    const auto custom = ynix_ai_engine::format_chat_prompt({{"system", "Meu sistema"}, {"user", "Oi"}}, model);
    require(custom == "<|im_start|>system\nMeu sistema<|im_end|>\n"
                      "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n",
            "explicit system message did not override the template default");

    ynix_ai_engine::GgufInfo qwen3_template;
    qwen3_template.metadata.emplace_back("tokenizer.chat_template",
        R"({%- if messages[0].role == 'system' %}{{- '<|im_start|>system\n' + messages[0].content + '<|im_end|>\n' }}{%- endif %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}{%- endif %})");
    const auto qwen3_prompt = ynix_ai_engine::format_chat_prompt({{"user", "Oi"}}, qwen3_template);
    require(qwen3_prompt == "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n",
            "dynamic Qwen3 system template expression was incorrectly used as a default message");

    ynix_ai_engine::GgufInfo qwen35_template;
    qwen35_template.metadata.emplace_back("general.architecture", std::string("qwen35"));
    const auto qwen35_prompt = ynix_ai_engine::format_chat_prompt({{"user", "Oi"}}, qwen35_template);
    require(qwen35_prompt == "<|im_start|>user\nOi<|im_end|>\n<|im_start|>assistant\n<think>\n",
            "Qwen3.5 generation prompt must open the thinking channel");
}

struct FixtureTensor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::vector<std::byte> data;
    std::uint64_t offset{};
};

void append_u32(std::vector<std::byte>& out, std::uint32_t value) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<std::byte>((value >> (i * 8)) & 0xff));
}

void append_u16(std::vector<std::byte>& out, std::uint16_t value) {
    for (int i = 0; i < 2; ++i) out.push_back(static_cast<std::byte>((value >> (i * 8)) & 0xff));
}

void append_u64(std::vector<std::byte>& out, std::uint64_t value) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<std::byte>((value >> (i * 8)) & 0xff));
}

void append_string(std::vector<std::byte>& out, const std::string& value) {
    append_u64(out, value.size());
    for (const unsigned char byte : value) out.push_back(static_cast<std::byte>(byte));
}

std::vector<std::byte> make_header(const std::string& architecture,
                                   const std::vector<FixtureTensor>& tensors,
                                   std::uint32_t version = 3,
                                   const std::vector<std::string>* vocabulary = nullptr,
                                   const std::vector<std::uint64_t>* token_types = nullptr,
                                   std::uint32_t eos_token_id = 3,
                                   std::uint32_t context_length = 8) {
    std::vector<std::byte> out;
    for (const char c : std::string("GGUF")) out.push_back(static_cast<std::byte>(c));
    append_u32(out, version);
    append_u64(out, tensors.size());
    append_u64(out, 16);

    append_string(out, "general.architecture"); append_u32(out, 8); append_string(out, architecture);
    append_string(out, architecture + ".embedding_length"); append_u32(out, 4); append_u32(out, 4);
    append_string(out, architecture + ".block_count"); append_u32(out, 4); append_u32(out, 1);
    append_string(out, architecture + ".attention.head_count"); append_u32(out, 4); append_u32(out, 2);
    append_string(out, architecture + ".attention.head_count_kv"); append_u32(out, 4); append_u32(out, 1);
    append_string(out, architecture + ".context_length"); append_u32(out, 4); append_u32(out, context_length);
    append_string(out, architecture + ".rope.freq_base"); append_u32(out, 6);
    append_u32(out, std::bit_cast<std::uint32_t>(10000.0f));
    append_string(out, architecture + ".attention.layer_norm_rms_epsilon"); append_u32(out, 6);
    append_u32(out, std::bit_cast<std::uint32_t>(1e-5f));
    append_string(out, "general.alignment"); append_u32(out, 4); append_u32(out, 32);
    const std::vector<std::string> default_vocabulary{"a", "b", "c", "d"};
    const auto& tokens = vocabulary ? *vocabulary : default_vocabulary;
    const std::vector<std::uint64_t> default_token_types(tokens.size(), 1);
    const auto& types = token_types ? *token_types : default_token_types;
    require(types.size() == tokens.size(), "fixture tokenizer type count differs from vocabulary");
    append_string(out, "tokenizer.ggml.tokens"); append_u32(out, 9); append_u32(out, 8); append_u64(out, tokens.size());
    for (const auto& token : tokens) append_string(out, token);
    append_string(out, "tokenizer.ggml.merges"); append_u32(out, 9); append_u32(out, 8); append_u64(out, 0);
    append_string(out, "tokenizer.ggml.token_type"); append_u32(out, 9); append_u32(out, 4); append_u64(out, types.size());
    for (const auto type : types) append_u32(out, static_cast<std::uint32_t>(type));
    append_string(out, "tokenizer.ggml.bos_token_id"); append_u32(out, 4); append_u32(out, 0);
    append_string(out, "tokenizer.ggml.eos_token_id"); append_u32(out, 4); append_u32(out, eos_token_id);
    append_string(out, "fixture.signed_scalar"); append_u32(out, 5); append_u32(out, std::bit_cast<std::uint32_t>(std::int32_t{-7}));
    append_string(out, "fixture.signed_array"); append_u32(out, 9); append_u32(out, 3); append_u64(out, 3);
    append_u16(out, std::bit_cast<std::uint16_t>(std::int16_t{-2}));
    append_u16(out, std::bit_cast<std::uint16_t>(std::int16_t{4}));
    append_u16(out, std::bit_cast<std::uint16_t>(std::int16_t{-9}));

    for (const auto& tensor : tensors) {
        append_string(out, tensor.name);
        append_u32(out, static_cast<std::uint32_t>(tensor.dimensions.size()));
        for (const auto dim : tensor.dimensions) append_u64(out, dim);
        append_u32(out, 0); // F32
        append_u64(out, tensor.offset);
    }
    return out;
}

FixtureTensor make_f32_tensor(std::string name, std::vector<std::uint64_t> dimensions, bool identity = false, bool ones = false) {
    std::uint64_t count = 1;
    for (const auto dimension : dimensions) count *= dimension;
    std::vector<float> values(static_cast<std::size_t>(count), 0.0f);
    if (identity && dimensions.size() == 2) {
        for (std::size_t row = 0; row < dimensions[1]; ++row)
            for (std::size_t col = 0; col < dimensions[0]; ++col)
                values[row * dimensions[0] + col] = row == col ? 1.0f : 0.0f;
    }
    if (ones) std::fill(values.begin(), values.end(), 1.0f);
    FixtureTensor tensor{std::move(name), std::move(dimensions), std::vector<std::byte>(values.size() * sizeof(float)), 0};
    std::memcpy(tensor.data.data(), values.data(), tensor.data.size());
    return tensor;
}

std::vector<FixtureTensor> make_qwen_fixture_tensors(bool qwen3, std::size_t vocabulary_size = 4) {
    std::vector<FixtureTensor> tensors;
    tensors.push_back(make_f32_tensor("token_embd.weight", {4, vocabulary_size}, true));
    tensors.push_back(make_f32_tensor("output.weight", {4, vocabulary_size}, true));
    tensors.push_back(make_f32_tensor("output_norm.weight", {4}, false, true));
    tensors.push_back(make_f32_tensor("blk.0.attn_norm.weight", {4}, false, true));
    tensors.push_back(make_f32_tensor("blk.0.attn_q.weight", {4, 4}));
    tensors.push_back(make_f32_tensor("blk.0.attn_k.weight", {4, 2}));
    tensors.push_back(make_f32_tensor("blk.0.attn_v.weight", {4, 2}));
    tensors.push_back(make_f32_tensor("blk.0.attn_output.weight", {4, 4}));
    if (qwen3) {
        tensors.push_back(make_f32_tensor("blk.0.attn_q_norm.weight", {2}, false, true));
        tensors.push_back(make_f32_tensor("blk.0.attn_k_norm.weight", {2}, false, true));
    }
    tensors.push_back(make_f32_tensor("blk.0.ffn_norm.weight", {4}, false, true));
    tensors.push_back(make_f32_tensor("blk.0.ffn_gate.weight", {4, 4}));
    tensors.push_back(make_f32_tensor("blk.0.ffn_up.weight", {4, 4}));
    tensors.push_back(make_f32_tensor("blk.0.ffn_down.weight", {4, 4}));
    return tensors;
}

class TemporaryModel {
public:
    explicit TemporaryModel(bool qwen3, bool corrupt_first_tensor_offset = false,
                            std::uint32_t version = 3,
                            std::uint32_t context_length = 8) {
        const std::string architecture = qwen3 ? "qwen3" : "qwen2";
        auto tensors = make_qwen_fixture_tensors(qwen3);
        std::vector<std::byte> blob;
        for (auto& tensor : tensors) {
            const auto padding = (32 - blob.size() % 32) % 32;
            blob.insert(blob.end(), padding, std::byte{0});
            tensor.offset = blob.size();
            blob.insert(blob.end(), tensor.data.begin(), tensor.data.end());
        }
        if (corrupt_first_tensor_offset)
            tensors.front().offset = std::numeric_limits<std::uint64_t>::max();
        auto header = make_header(architecture, tensors, version, nullptr, nullptr, 3, context_length);
        const auto data_start = (header.size() + 31) & ~std::size_t{31};
        header = make_header(architecture, tensors, version, nullptr, nullptr, 3, context_length);
        require(header.size() <= data_start, "GGUF fixture header unexpectedly changed size");
        path_ = std::filesystem::temp_directory_path() /
            (architecture + "_ynix_cpu_fixture_" + std::to_string(context_length) + ".gguf");
        std::ofstream file(path_, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        const std::vector<std::byte> padding(data_start - header.size(), std::byte{0});
        file.write(reinterpret_cast<const char*>(padding.data()), static_cast<std::streamsize>(padding.size()));
        file.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        if (!file) throw std::runtime_error("failed to write temporary GGUF fixture");
    }
    ~TemporaryModel() { std::error_code ec; std::filesystem::remove(path_, ec); }
    const std::filesystem::path& path() const { return path_; }
private:
    std::filesystem::path path_;
};

class TemporaryGenerationModel {
public:
    explicit TemporaryGenerationModel(bool stop_on_eos) {
        constexpr std::uint32_t im_start_id = 256;
        constexpr std::uint32_t eos_id = 257;
        std::vector<std::string> vocabulary;
        vocabulary.reserve(258);
        std::uint32_t extra = 0;
        for (std::uint32_t byte = 0; byte < 256; ++byte) {
            const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                                 (byte >= 174 && byte <= 255);
            vocabulary.push_back(test_utf8_codepoint(visible ? byte : 256 + extra++));
        }
        vocabulary.emplace_back("<|im_start|>");
        vocabulary.emplace_back("<|im_end|>");
        std::vector<std::uint64_t> token_types(vocabulary.size(), 1);
        token_types[im_start_id] = 3;
        token_types[eos_id] = 3;

        auto tensors = make_qwen_fixture_tensors(false, vocabulary.size());
        const auto set_f32 = [](FixtureTensor& tensor, std::size_t index, float value) {
            const auto offset = index * sizeof(float);
            std::memcpy(tensor.data.data() + offset, &value, sizeof(value));
        };
        // The final newline in the formatted prompt and generated "a" share a simple hidden state.
        set_f32(tensors[0], 10 * 4, 1.0f);
        set_f32(tensors[0], static_cast<std::size_t>('a') * 4, 1.0f);
        set_f32(tensors[1], static_cast<std::size_t>(stop_on_eos ? eos_id : 'a') * 4, 2.0f);

        std::vector<std::byte> blob;
        for (auto& tensor : tensors) {
            const auto padding = (32 - blob.size() % 32) % 32;
            blob.insert(blob.end(), padding, std::byte{0});
            tensor.offset = blob.size();
            blob.insert(blob.end(), tensor.data.begin(), tensor.data.end());
        }
        auto header = make_header("qwen2", tensors, 3, &vocabulary, &token_types, eos_id, 64);
        const auto data_start = (header.size() + 31) & ~std::size_t{31};
        header = make_header("qwen2", tensors, 3, &vocabulary, &token_types, eos_id, 64);
        require(header.size() <= data_start, "generation fixture header unexpectedly changed size");
        path_ = std::filesystem::temp_directory_path() /
            (stop_on_eos ? "qwen_stop_ynix_cpu_fixture.gguf" : "qwen_length_ynix_cpu_fixture.gguf");
        std::ofstream file(path_, std::ios::binary | std::ios::trunc);
        file.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        const std::vector<std::byte> padding(data_start - header.size(), std::byte{0});
        file.write(reinterpret_cast<const char*>(padding.data()), static_cast<std::streamsize>(padding.size()));
        file.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
        if (!file) throw std::runtime_error("failed to write generation GGUF fixture");
    }
    ~TemporaryGenerationModel() { std::error_code ec; std::filesystem::remove(path_, ec); }
    const std::filesystem::path& path() const { return path_; }
private:
    std::filesystem::path path_;
};

void test_gguf_rejects_wrapped_tensor_offset() {
    TemporaryModel fixture(false, true);
    bool rejected = false;
    try { ynix_ai_engine::MappedGguf model(fixture.path()); }
    catch (const std::runtime_error&) { rejected = true; }
    require(rejected, "GGUF tensor offset overflow wrapped into the mapped file range");
}

void test_gguf_v2_mapping() {
    TemporaryModel fixture(false, false, 2);
    ynix_ai_engine::MappedGguf model(fixture.path());
    require(model.info().version == 2, "GGUF v2 version was not retained");
    require(model.info().tensors.size() == make_qwen_fixture_tensors(false).size(),
            "GGUF v2 tensor table was not parsed");
    model.validate_tensor_ranges();
    for (const auto& tensor : model.info().tensors)
        require(model.tensor_data(tensor).size() == ynix_ai_engine::tensor_byte_size(tensor),
                "GGUF v2 mapped tensor span has an unexpected size");
}

void test_tiny_qwen_forward(bool qwen3) {
    TemporaryModel fixture(qwen3);
    const auto info = ynix_ai_engine::read_gguf(fixture.path());
    const auto* signed_scalar = info.find_metadata("fixture.signed_scalar");
    const auto* signed_array = info.find_metadata("fixture.signed_array");
    require(signed_scalar && std::get_if<std::int64_t>(signed_scalar) &&
            *std::get_if<std::int64_t>(signed_scalar) == -7,
            "GGUF signed scalar metadata was not preserved");
    require(signed_array && std::get_if<std::vector<std::int64_t>>(signed_array) &&
            *std::get_if<std::vector<std::int64_t>>(signed_array) == std::vector<std::int64_t>{-2, 4, -9},
            "GGUF signed array metadata was not preserved");
    ynix_ai_engine::QwenRuntime runtime(fixture.path(), 8);
    const auto logits = runtime.forward_token(0, 0);
    require(logits.size() == 4, "tiny Qwen forward returned wrong vocabulary width");
    const auto best = static_cast<std::size_t>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    require(best == 0, "tiny Qwen forward chose wrong identity-embedding logit");
    const auto next_logits = runtime.forward_token(1, 1);
    const auto next_best = static_cast<std::size_t>(std::distance(next_logits.begin(), std::max_element(next_logits.begin(), next_logits.end())));
    require(next_best == 1, "tiny Qwen incremental KV forward chose wrong logit");
    runtime.reset();
    require(runtime.forward_token(0, 0, false).empty(),
            "forward pass without requested logits unexpectedly projected the vocabulary");
    const auto skipped_intermediate_logits = runtime.forward_token(1, 1);
    require(skipped_intermediate_logits == next_logits,
            "skipping intermediate prompt logits changed the next-token logits");
    const std::array<std::uint32_t, 1> suffix{1};
    const auto sequence_logits = runtime.evaluate_raw_prompt("a", suffix);
    runtime.reset();
    runtime.forward_token(0, 0);
    const auto incremental_logits = runtime.forward_token(1, 1);
    require(sequence_logits == incremental_logits,
            "raw prompt with token-ID suffix differs from incremental forward");
    const std::array<std::uint32_t, 2> diagnostic_suffix{1, 2};
    const auto diagnostics = runtime.evaluate_incremental_raw_prompt("a", diagnostic_suffix);
    require(diagnostics.logits.size() == 4,
            "incremental decode diagnostics returned the wrong logits width");
    require(diagnostics.layer_outputs.size() == runtime.config().layer_count,
            "incremental decode diagnostics did not capture every layer");
    for (const auto& layer_output : diagnostics.layer_outputs)
        require(layer_output.size() == runtime.config().hidden_size,
                "incremental decode diagnostics returned a malformed layer activation");
    runtime.reset();
    runtime.forward_token(0, 0);
    runtime.forward_token(1, 1, false);
    const auto diagnostic_reference_logits = runtime.forward_token(2, 2);
    require(diagnostics.logits == diagnostic_reference_logits,
            "incremental decode diagnostics changed the logits for the same token sequence");
    if (runtime.vulkan_available()) {
        const auto qkv_comparisons = runtime.diagnose_first_layer_qkv(1);
        require(qkv_comparisons.size() == 3,
                "first-layer QKV diagnostic did not compare three projections");
        for (const auto& comparison : qkv_comparisons) {
            require(comparison.values > 0 && std::isfinite(comparison.max_absolute_error) &&
                    std::isfinite(comparison.rmse),
                    "first-layer QKV diagnostic returned invalid error metrics");
        }
    }

    constexpr std::size_t chunk_boundary_prompt_tokens = 513;
    std::vector<std::uint32_t> long_suffix(chunk_boundary_prompt_tokens - 1);
    for (std::size_t i = 0; i < long_suffix.size(); ++i)
        long_suffix[i] = static_cast<std::uint32_t>(1 + i % 3);
    TemporaryModel long_fixture(qwen3, false, 3, 640);
    ynix_ai_engine::QwenRuntime long_runtime(long_fixture.path(), 640);
    const auto long_prefill_logits = long_runtime.evaluate_raw_prompt("a", long_suffix);
    long_runtime.reset();
    std::vector<float> long_incremental_logits = long_runtime.forward_token(0, 0);
    for (std::size_t position = 1; position < chunk_boundary_prompt_tokens; ++position)
        long_incremental_logits = long_runtime.forward_token(long_suffix[position - 1], position);
    require(long_prefill_logits == long_incremental_logits,
            "513-token prefill differs from incremental forward across the 512-token Vulkan chunk boundary");
}

void test_generation_stops_on_eos_and_respects_token_limit() {
    {
        TemporaryGenerationModel fixture(true);
        ynix_ai_engine::QwenRuntime runtime(fixture.path(), 64);
        ynix_ai_engine::GenerationOptions options;
        options.max_tokens = 4;
        std::string streamed;
        const auto result = runtime.generate({{"user", "a"}}, options,
            [&](std::string_view chunk) { streamed.append(chunk); });
        require(result.finish_reason == "stop", "generation did not report EOS termination");
        require(result.token_ids.empty() && result.text.empty() && streamed.empty(),
                "EOS token leaked into generated text or stream");
        require(result.prompt_tokens > 0, "generation did not report prompt token count");
    }
    {
        TemporaryGenerationModel fixture(false);
        ynix_ai_engine::QwenRuntime runtime(fixture.path(), 64);
        ynix_ai_engine::GenerationOptions options;
        options.max_tokens = 3;
        std::string streamed;
        const auto result = runtime.generate({{"user", "a"}}, options,
            [&](std::string_view chunk) { streamed.append(chunk); });
        require(result.finish_reason == "length", "generation did not report max-token termination");
        require(result.token_ids == std::vector<std::uint32_t>{'a', 'a', 'a'},
                "generation did not stop at the configured token limit");
        require(result.decode_forward_tokens == 2,
                "decode-forward counter does not match the incremental steps for a length-limited response");
        const auto expected_cpu_attention_tokens = runtime.config().layer_count *
            (result.prompt_tokens + result.decode_forward_tokens);
        require(result.cpu_attention_tokens + result.gpu_attention_tokens ==
                    expected_cpu_attention_tokens,
                "attention backend counters omit one or more prefill/decode attention steps");
        require(result.text == "aaa" && streamed == "aaa",
                "generation text or token callback differs from generated IDs");

        options.max_tokens = std::numeric_limits<std::size_t>::max();
        bool rejected_overflow = false;
        try { (void)runtime.generate({{"user", "a"}}, options); }
        catch (const std::out_of_range&) { rejected_overflow = true; }
        require(rejected_overflow, "generation accepted a token limit that overflowed context arithmetic");
    }
}

void test_json_unicode_round_trip() {
    const auto value = ynix_ai_engine::parse_json(R"({"prompt":"Ol\u00e1 \uD83D\uDE0A","max_tokens":2})");
    const auto* prompt = value.find("prompt");
    const auto* count = value.find("max_tokens");
    const std::string expected = "Ol\xC3\xA1 \xF0\x9F\x98\x8A";
    require(prompt && prompt->string() && *prompt->string() == expected, "JSON Unicode escape decoding failed");
    require(count && count->number() && *count->number() == 2, "JSON number parsing failed");
    const auto serialized = ynix_ai_engine::serialize_json(value);
    const auto reparsed = ynix_ai_engine::parse_json(serialized);
    require(reparsed.find("prompt") && *reparsed.find("prompt")->string() == *prompt->string(),
            "JSON serialization round trip failed");
    for (const auto invalid : {"01", "-02"}) {
        bool rejected = false;
        try { (void)ynix_ai_engine::parse_json(invalid); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected, "JSON parser accepted an integer with a leading zero");
    }
}

} // namespace

int main() {
    try {
        test_q4_k_decode();
        test_quantized_fp16_subnormal_scales();
        test_q6_k_decode();
        test_q5_k_and_q8_0_decode();
        test_cpu_matvec_f32();
        test_cpu_bf16_paths();
        test_cpu_quantized_matvec();
        test_vulkan_quantized_matvec();
        test_vulkan_batched_weight_uploads();
        test_vulkan_causal_attention_and_output_projection();
        test_vulkan_fused_qkv_attention();
        test_vulkan_qwen_decode_chain();
        test_vulkan_scalar_weight_types();
        test_vulkan_fused_swiglu();
        test_cpu_load_fp16_subnormals();
        test_transformer_ops();
        test_sampler_options_and_seed();
        test_gqa_kv_cache();
        test_tokenizer_special_tokens();
        test_tokenizer_utf8_byte_bpe();
        test_tokenizer_all_byte_values();
        test_qwen2_pretokenizer_rules();
        test_chat_template_default_system_message();
        test_tiny_qwen_forward(false);
        test_tiny_qwen_forward(true);
        test_generation_stops_on_eos_and_respects_token_limit();
        test_gguf_rejects_wrapped_tensor_offset();
        test_gguf_v2_mapping();
        test_json_unicode_round_trip();
        std::cout << "All core tests passed.\n";
    } catch (const std::exception& error) {
        std::cerr << "Core test failure: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
