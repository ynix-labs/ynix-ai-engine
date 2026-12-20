#include "ynix_ai_engine/vulkan_backend.hpp"

#define VK_NO_PROTOTYPES
#include <volk.h>

#include "quantized_gemv_spirv.hpp"
#include "quantized_gemv_prefill_spirv.hpp"
#include "silu_gate_spirv.hpp"
#include "causal_attention_spirv.hpp"
#include "qkv_transform_spirv.hpp"
#include "qkv_transform_prefill_spirv.hpp"
#include "residual_rms_spirv.hpp"
#include "residual_rms_prefill_spirv.hpp"

#ifndef YNIX_TOKEN_TILE_WIDTH
#define YNIX_TOKEN_TILE_WIDTH 8
#endif
#ifndef YNIX_PREFILL_TOKEN_TILE_WIDTH
#define YNIX_PREFILL_TOKEN_TILE_WIDTH YNIX_TOKEN_TILE_WIDTH
#endif
#ifndef YNIX_OUTPUT_ROW_TILE
#define YNIX_OUTPUT_ROW_TILE 1
#endif
#ifndef YNIX_PREFILL_WORKGROUP_SIZE
#define YNIX_PREFILL_WORKGROUP_SIZE 64
#endif

static_assert(YNIX_TOKEN_TILE_WIDTH == ynix_ai_engine::detail::quantized_gemv_token_tile_width,
              "C++ GEMV tile width must match the embedded Vulkan shader; regenerate SPIR-V with the same value");
static_assert(ynix_ai_engine::detail::quantized_gemv_output_row_tile == 1,
              "Decode GEMV shader must keep one output row per workgroup");
static_assert(YNIX_PREFILL_TOKEN_TILE_WIDTH == ynix_ai_engine::detail::quantized_gemv_prefill_token_tile_width,
              "C++ prefill token tile must match its embedded Vulkan shader; regenerate SPIR-V with the same value");
static_assert(YNIX_OUTPUT_ROW_TILE == ynix_ai_engine::detail::quantized_gemv_prefill_output_row_tile,
              "C++ prefill row tile must match its embedded Vulkan shader; regenerate SPIR-V with the same value");
static_assert(YNIX_PREFILL_WORKGROUP_SIZE == ynix_ai_engine::detail::quantized_gemv_prefill_workgroup_size,
              "C++ prefill workgroup size must match its embedded Vulkan shader; regenerate SPIR-V with the same value");

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace ynix_ai_engine {
namespace {

void check_vk(VkResult result, const char* operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed with VkResult " + std::to_string(result));
}

struct Buffer {
    VkBuffer handle{VK_NULL_HANDLE};
    VkDeviceMemory memory{VK_NULL_HANDLE};
    VkDeviceSize allocation_size{};
    VkDeviceSize size{};
    void* mapped{};
    bool device_local{};
};

} // namespace

struct VulkanBackend::Impl {
    struct WeightUploadRequest {
        const std::byte* key{};
        std::span<const std::byte> bytes;
    };
    struct DeviceKvCache {
        Buffer keys;
        Buffer values;
        std::size_t capacity{};
        std::size_t length{};
        bool disabled{};
    };

    VkInstance instance{VK_NULL_HANDLE};
    VkPhysicalDevice physical_device{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};
    VkQueue queue{VK_NULL_HANDLE};
    VkFence submit_fence{VK_NULL_HANDLE};
    std::uint32_t queue_family{};
    VkCommandPool command_pool{VK_NULL_HANDLE};
    VkCommandBuffer command_buffer{VK_NULL_HANDLE};
    VkDescriptorSetLayout descriptor_layout{VK_NULL_HANDLE};
    VkDescriptorSetLayout attention_descriptor_layout{VK_NULL_HANDLE};
    VkDescriptorPool descriptor_pool{VK_NULL_HANDLE};
    std::array<VkDescriptorSet, 11> descriptor_sets{};
    std::array<VkDescriptorSet, 429> chain_descriptor_sets{};
    std::array<VkDescriptorSet, 39> chain_input_norm_descriptor_sets{};
    VkDescriptorSet initial_norm_descriptor_set{VK_NULL_HANDLE};
    VkDescriptorSet final_norm_descriptor_set{VK_NULL_HANDLE};
    std::array<VkDescriptorSet, 3> logits_descriptor_sets{};
    VkDescriptorSet attention_descriptor_set{VK_NULL_HANDLE};
    std::array<VkDescriptorSet, 39> chain_attention_descriptor_sets{};
    VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
    VkPipelineLayout attention_pipeline_layout{VK_NULL_HANDLE};
    VkPipeline pipeline{VK_NULL_HANDLE};
    VkPipeline prefill_pipeline{VK_NULL_HANDLE};
    VkPipeline silu_pipeline{VK_NULL_HANDLE};
    VkPipeline attention_pipeline{VK_NULL_HANDLE};
    VkPipeline qkv_transform_pipeline{VK_NULL_HANDLE};
    VkPipeline qkv_transform_prefill_pipeline{VK_NULL_HANDLE};
    VkPipeline residual_rms_pipeline{VK_NULL_HANDLE};
    VkPipeline residual_rms_prefill_pipeline{VK_NULL_HANDLE};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    std::string name;
    std::size_t local_memory{};
    std::size_t local_memory_budget{};
    std::size_t local_memory_usage{};
    std::size_t available_local_memory{};
    bool memory_budget_supported{};
    bool shader_info_supported{};
    std::size_t configured_weight_budget{};
    std::size_t effective_weight_budget{};
    std::size_t resident_weight_bytes{};
    std::size_t current_device_local_bytes{};
    std::size_t peak_device_local_bytes{};
    std::size_t queue_submissions{};
    std::size_t fence_waits{};
    std::size_t weight_upload_submissions{};
    bool command_buffer_recording{};
    bool pending_weight_copies{};
    Buffer staging;
    Buffer input;
    Buffer qkv_input_device;
    std::array<Buffer, 39> chain_inputs;
    Buffer output;
    Buffer pair_output;
    Buffer logits_output;
    Buffer layer_trace;
    Buffer temporary;
    Buffer qkv_workspace;
    Buffer hidden_pair;
    Buffer norm_pair;
    std::unordered_map<const std::byte*, Buffer> weight_buffers;
    std::unordered_map<const std::byte*, bool> rejected_weights;
    std::vector<DeviceKvCache> device_kv_caches;
    VkDeviceSize staging_capacity{16u * 1024u * 1024u};

    explicit Impl(std::size_t weight_budget) : configured_weight_budget(weight_budget) {
        try { initialize(); }
        catch (...) { cleanup(); throw; }
    }

    bool supports_memory_budget(VkPhysicalDevice candidate) const {
        std::uint32_t count = 0;
        check_vk(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, nullptr),
                 "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> extensions(count);
        check_vk(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, extensions.data()),
                 "vkEnumerateDeviceExtensionProperties");
        return std::any_of(extensions.begin(), extensions.end(), [](const auto& extension) {
            return std::strcmp(extension.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        });
    }

    bool supports_shader_info(VkPhysicalDevice candidate) const {
        std::uint32_t count = 0;
        check_vk(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, nullptr),
                 "vkEnumerateDeviceExtensionProperties");
        std::vector<VkExtensionProperties> extensions(count);
        check_vk(vkEnumerateDeviceExtensionProperties(candidate, nullptr, &count, extensions.data()),
                 "vkEnumerateDeviceExtensionProperties");
        return std::any_of(extensions.begin(), extensions.end(), [](const auto& extension) {
            return std::strcmp(extension.extensionName, VK_AMD_SHADER_INFO_EXTENSION_NAME) == 0;
        });
    }

    void refresh_memory_budget() {
        local_memory = 0;
        local_memory_budget = 0;
        local_memory_usage = 0;
        VkPhysicalDeviceMemoryProperties queried_properties{};
        if (memory_budget_supported && vkGetPhysicalDeviceMemoryProperties2) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
            VkPhysicalDeviceMemoryProperties2 properties2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2};
            properties2.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(physical_device, &properties2);
            queried_properties = properties2.memoryProperties;
            for (std::uint32_t i = 0; i < queried_properties.memoryHeapCount; ++i) {
                if ((queried_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) continue;
                local_memory += static_cast<std::size_t>(queried_properties.memoryHeaps[i].size);
                local_memory_budget += static_cast<std::size_t>(budget.heapBudget[i]);
                local_memory_usage += static_cast<std::size_t>(budget.heapUsage[i]);
            }
        } else {
            vkGetPhysicalDeviceMemoryProperties(physical_device, &queried_properties);
            memory_budget_supported = false;
            for (std::uint32_t i = 0; i < queried_properties.memoryHeapCount; ++i) {
                if ((queried_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) == 0) continue;
                local_memory += static_cast<std::size_t>(queried_properties.memoryHeaps[i].size);
            }
            local_memory_budget = local_memory;
        }
        memory_properties = queried_properties;
        available_local_memory = local_memory_budget > local_memory_usage
            ? local_memory_budget - local_memory_usage : 0;
    }

    void initialize() {
        check_vk(volkInitialize(), "volkInitialize");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "Ynix AI Engine";
        app.applicationVersion = VK_MAKE_API_VERSION(0, 0, 2, 0);
        app.pEngineName = "Ynix AI Engine";
        app.engineVersion = VK_MAKE_API_VERSION(0, 0, 2, 0);
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo instance_info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instance_info.pApplicationInfo = &app;
        check_vk(vkCreateInstance(&instance_info, nullptr, &instance), "vkCreateInstance");
        volkLoadInstance(instance);

        std::uint32_t physical_count = 0;
        check_vk(vkEnumeratePhysicalDevices(instance, &physical_count, nullptr), "vkEnumeratePhysicalDevices");
        if (physical_count == 0) throw std::runtime_error("Vulkan nao encontrou dispositivo fisico");
        std::vector<VkPhysicalDevice> physical_devices(physical_count);
        check_vk(vkEnumeratePhysicalDevices(instance, &physical_count, physical_devices.data()), "vkEnumeratePhysicalDevices");

        int best_score = std::numeric_limits<int>::min();
        for (const auto candidate : physical_devices) {
            VkPhysicalDeviceProperties candidate_properties{};
            vkGetPhysicalDeviceProperties(candidate, &candidate_properties);
            std::uint32_t family_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, nullptr);
            std::vector<VkQueueFamilyProperties> families(family_count);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &family_count, families.data());
            for (std::uint32_t family = 0; family < family_count; ++family) {
                if ((families[family].queueFlags & VK_QUEUE_COMPUTE_BIT) == 0) continue;
                int score = candidate_properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1000 : 0;
                if (candidate_properties.vendorID == 0x1002) score += 100;
                if (score <= best_score) continue;
                best_score = score;
                physical_device = candidate;
                queue_family = family;
                properties = candidate_properties;
                memory_budget_supported = supports_memory_budget(candidate);
                shader_info_supported = supports_shader_info(candidate);
            }
        }
        if (physical_device == VK_NULL_HANDLE) throw std::runtime_error("Vulkan nao encontrou fila compute");
        name = properties.deviceName;
        vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = queue_family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        std::array<const char*, 2> enabled_extensions{};
        std::uint32_t enabled_extension_count = 0;
        if (memory_budget_supported) enabled_extensions[enabled_extension_count++] = VK_EXT_MEMORY_BUDGET_EXTENSION_NAME;
        if (shader_info_supported) enabled_extensions[enabled_extension_count++] = VK_AMD_SHADER_INFO_EXTENSION_NAME;
        device_info.enabledExtensionCount = enabled_extension_count;
        device_info.ppEnabledExtensionNames = enabled_extensions.data();
        check_vk(vkCreateDevice(physical_device, &device_info, nullptr, &device), "vkCreateDevice");
        volkLoadDevice(device);
        refresh_memory_budget();
        const auto safe_available = available_local_memory - available_local_memory / 4;
        effective_weight_budget = configured_weight_budget != 0
            ? std::min(configured_weight_budget, safe_available) : safe_available;
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check_vk(vkCreateFence(device, &fence_info, nullptr, &submit_fence), "vkCreateFence");

        VkCommandPoolCreateInfo command_pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        command_pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        command_pool_info.queueFamilyIndex = queue_family;
        check_vk(vkCreateCommandPool(device, &command_pool_info, nullptr, &command_pool), "vkCreateCommandPool");
        VkCommandBufferAllocateInfo command_info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        command_info.commandPool = command_pool;
        command_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        command_info.commandBufferCount = 1;
        check_vk(vkAllocateCommandBuffers(device, &command_info, &command_buffer), "vkAllocateCommandBuffers");

        std::array<VkDescriptorSetLayoutBinding, 4> bindings{};
        for (std::uint32_t i = 0; i < bindings.size(); ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo descriptor_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        descriptor_info.bindingCount = static_cast<std::uint32_t>(bindings.size());
        descriptor_info.pBindings = bindings.data();
        check_vk(vkCreateDescriptorSetLayout(device, &descriptor_info, nullptr, &descriptor_layout), "vkCreateDescriptorSetLayout");

        std::array<VkDescriptorSetLayoutBinding, 4> attention_bindings{};
        for (std::uint32_t i = 0; i < attention_bindings.size(); ++i) {
            attention_bindings[i].binding = i;
            attention_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            attention_bindings[i].descriptorCount = 1;
            attention_bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo attention_descriptor_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        attention_descriptor_info.bindingCount = static_cast<std::uint32_t>(attention_bindings.size());
        attention_descriptor_info.pBindings = attention_bindings.data();
        check_vk(vkCreateDescriptorSetLayout(device, &attention_descriptor_info, nullptr,
                                             &attention_descriptor_layout),
                 "vkCreateDescriptorSetLayout(attention)");

        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = sizeof(std::array<std::uint32_t, 10>);
        VkPipelineLayoutCreateInfo pipeline_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        pipeline_layout_info.setLayoutCount = 1;
        pipeline_layout_info.pSetLayouts = &descriptor_layout;
        pipeline_layout_info.pushConstantRangeCount = 1;
        pipeline_layout_info.pPushConstantRanges = &push_range;
        check_vk(vkCreatePipelineLayout(device, &pipeline_layout_info, nullptr, &pipeline_layout), "vkCreatePipelineLayout");

        VkShaderModuleCreateInfo shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader_info.codeSize = detail::quantized_gemv_spirv.size() * sizeof(std::uint32_t);
        shader_info.pCode = detail::quantized_gemv_spirv.data();
        VkShaderModule shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &shader_info, nullptr, &shader), "vkCreateShaderModule");
        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = shader;
        stage.pName = "main";
        VkComputePipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline_info.stage = stage;
        pipeline_info.layout = pipeline_layout;
        const auto pipeline_result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
        vkDestroyShaderModule(device, shader, nullptr);
        check_vk(pipeline_result, "vkCreateComputePipelines");

        VkShaderModuleCreateInfo prefill_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        prefill_shader_info.codeSize = detail::quantized_gemv_prefill_spirv.size() * sizeof(std::uint32_t);
        prefill_shader_info.pCode = detail::quantized_gemv_prefill_spirv.data();
        VkShaderModule prefill_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &prefill_shader_info, nullptr, &prefill_shader),
                 "vkCreateShaderModule(prefill GEMV)");
        VkPipelineShaderStageCreateInfo prefill_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        prefill_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        prefill_stage.module = prefill_shader;
        prefill_stage.pName = "main";
        VkComputePipelineCreateInfo prefill_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        prefill_pipeline_info.stage = prefill_stage;
        prefill_pipeline_info.layout = pipeline_layout;
        const auto prefill_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &prefill_pipeline_info, nullptr, &prefill_pipeline);
        vkDestroyShaderModule(device, prefill_shader, nullptr);
        check_vk(prefill_pipeline_result, "vkCreateComputePipelines(prefill GEMV)");

        VkShaderModuleCreateInfo silu_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        silu_shader_info.codeSize = detail::silu_gate_spirv.size() * sizeof(std::uint32_t);
        silu_shader_info.pCode = detail::silu_gate_spirv.data();
        VkShaderModule silu_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &silu_shader_info, nullptr, &silu_shader), "vkCreateShaderModule(silu)");
        VkPipelineShaderStageCreateInfo silu_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        silu_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        silu_stage.module = silu_shader;
        silu_stage.pName = "main";
        VkComputePipelineCreateInfo silu_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        silu_pipeline_info.stage = silu_stage;
        silu_pipeline_info.layout = pipeline_layout;
        const auto silu_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &silu_pipeline_info, nullptr, &silu_pipeline);
        vkDestroyShaderModule(device, silu_shader, nullptr);
        check_vk(silu_pipeline_result, "vkCreateComputePipelines(silu)");

        VkShaderModuleCreateInfo qkv_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        qkv_shader_info.codeSize = detail::qkv_transform_spirv.size() * sizeof(std::uint32_t);
        qkv_shader_info.pCode = detail::qkv_transform_spirv.data();
        VkShaderModule qkv_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &qkv_shader_info, nullptr, &qkv_shader),
                 "vkCreateShaderModule(qkv transform)");
        VkPipelineShaderStageCreateInfo qkv_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        qkv_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        qkv_stage.module = qkv_shader;
        qkv_stage.pName = "main";
        VkComputePipelineCreateInfo qkv_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        qkv_pipeline_info.stage = qkv_stage;
        qkv_pipeline_info.layout = pipeline_layout;
        const auto qkv_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &qkv_pipeline_info, nullptr, &qkv_transform_pipeline);
        vkDestroyShaderModule(device, qkv_shader, nullptr);
        check_vk(qkv_pipeline_result, "vkCreateComputePipelines(qkv transform)");

        VkShaderModuleCreateInfo qkv_prefill_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        qkv_prefill_shader_info.codeSize = detail::qkv_transform_prefill_spirv.size() * sizeof(std::uint32_t);
        qkv_prefill_shader_info.pCode = detail::qkv_transform_prefill_spirv.data();
        VkShaderModule qkv_prefill_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &qkv_prefill_shader_info, nullptr, &qkv_prefill_shader),
                 "vkCreateShaderModule(prefill QKV transform)");
        VkPipelineShaderStageCreateInfo qkv_prefill_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        qkv_prefill_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        qkv_prefill_stage.module = qkv_prefill_shader;
        qkv_prefill_stage.pName = "main";
        VkComputePipelineCreateInfo qkv_prefill_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        qkv_prefill_pipeline_info.stage = qkv_prefill_stage;
        qkv_prefill_pipeline_info.layout = pipeline_layout;
        const auto qkv_prefill_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &qkv_prefill_pipeline_info, nullptr, &qkv_transform_prefill_pipeline);
        vkDestroyShaderModule(device, qkv_prefill_shader, nullptr);
        check_vk(qkv_prefill_pipeline_result, "vkCreateComputePipelines(prefill QKV transform)");

        VkShaderModuleCreateInfo residual_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        residual_shader_info.codeSize = detail::residual_rms_spirv.size() * sizeof(std::uint32_t);
        residual_shader_info.pCode = detail::residual_rms_spirv.data();
        VkShaderModule residual_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &residual_shader_info, nullptr, &residual_shader),
                 "vkCreateShaderModule(residual RMSNorm)");
        VkPipelineShaderStageCreateInfo residual_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        residual_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        residual_stage.module = residual_shader;
        residual_stage.pName = "main";
        VkComputePipelineCreateInfo residual_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        residual_pipeline_info.stage = residual_stage;
        residual_pipeline_info.layout = pipeline_layout;
        const auto residual_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &residual_pipeline_info, nullptr, &residual_rms_pipeline);
        vkDestroyShaderModule(device, residual_shader, nullptr);
        check_vk(residual_pipeline_result, "vkCreateComputePipelines(residual RMSNorm)");

        VkShaderModuleCreateInfo residual_prefill_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        residual_prefill_shader_info.codeSize = detail::residual_rms_prefill_spirv.size() * sizeof(std::uint32_t);
        residual_prefill_shader_info.pCode = detail::residual_rms_prefill_spirv.data();
        VkShaderModule residual_prefill_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &residual_prefill_shader_info, nullptr, &residual_prefill_shader),
                 "vkCreateShaderModule(prefill residual RMSNorm)");
        VkPipelineShaderStageCreateInfo residual_prefill_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        residual_prefill_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        residual_prefill_stage.module = residual_prefill_shader;
        residual_prefill_stage.pName = "main";
        VkComputePipelineCreateInfo residual_prefill_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        residual_prefill_pipeline_info.stage = residual_prefill_stage;
        residual_prefill_pipeline_info.layout = pipeline_layout;
        const auto residual_prefill_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &residual_prefill_pipeline_info, nullptr, &residual_rms_prefill_pipeline);
        vkDestroyShaderModule(device, residual_prefill_shader, nullptr);
        check_vk(residual_prefill_pipeline_result, "vkCreateComputePipelines(prefill residual RMSNorm)");

        VkPushConstantRange attention_push_range{};
        attention_push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        attention_push_range.offset = 0;
        attention_push_range.size = sizeof(std::array<std::uint32_t, 5>);
        VkPipelineLayoutCreateInfo attention_layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        attention_layout_info.setLayoutCount = 1;
        attention_layout_info.pSetLayouts = &attention_descriptor_layout;
        attention_layout_info.pushConstantRangeCount = 1;
        attention_layout_info.pPushConstantRanges = &attention_push_range;
        check_vk(vkCreatePipelineLayout(device, &attention_layout_info, nullptr, &attention_pipeline_layout),
                 "vkCreatePipelineLayout(attention)");

        VkShaderModuleCreateInfo attention_shader_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        attention_shader_info.codeSize = detail::causal_attention_spirv.size() * sizeof(std::uint32_t);
        attention_shader_info.pCode = detail::causal_attention_spirv.data();
        VkShaderModule attention_shader = VK_NULL_HANDLE;
        check_vk(vkCreateShaderModule(device, &attention_shader_info, nullptr, &attention_shader),
                 "vkCreateShaderModule(attention)");
        VkPipelineShaderStageCreateInfo attention_stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        attention_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        attention_stage.module = attention_shader;
        attention_stage.pName = "main";
        VkComputePipelineCreateInfo attention_pipeline_info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        attention_pipeline_info.stage = attention_stage;
        attention_pipeline_info.layout = attention_pipeline_layout;
        const auto attention_pipeline_result = vkCreateComputePipelines(
            device, VK_NULL_HANDLE, 1, &attention_pipeline_info, nullptr, &attention_pipeline);
        vkDestroyShaderModule(device, attention_shader, nullptr);
        check_vk(attention_pipeline_result, "vkCreateComputePipelines(attention)");

        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2096};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = 524;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        check_vk(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        std::array<VkDescriptorSetLayout, 440> set_layouts{};
        set_layouts.fill(descriptor_layout);
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = descriptor_pool;
        set_info.descriptorSetCount = static_cast<std::uint32_t>(descriptor_sets.size());
        set_info.pSetLayouts = set_layouts.data();
        check_vk(vkAllocateDescriptorSets(device, &set_info, descriptor_sets.data()), "vkAllocateDescriptorSets");
        auto chain_set_layouts = std::span<const VkDescriptorSetLayout>(set_layouts).subspan(11);
        VkDescriptorSetAllocateInfo chain_set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        chain_set_info.descriptorPool = descriptor_pool;
        chain_set_info.descriptorSetCount = static_cast<std::uint32_t>(chain_descriptor_sets.size());
        chain_set_info.pSetLayouts = chain_set_layouts.data();
        check_vk(vkAllocateDescriptorSets(device, &chain_set_info, chain_descriptor_sets.data()),
                 "vkAllocateDescriptorSets(chain)");
        std::array<VkDescriptorSetLayout, 39> input_norm_layouts{};
        input_norm_layouts.fill(descriptor_layout);
        VkDescriptorSetAllocateInfo input_norm_set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        input_norm_set_info.descriptorPool = descriptor_pool;
        input_norm_set_info.descriptorSetCount = static_cast<std::uint32_t>(chain_input_norm_descriptor_sets.size());
        input_norm_set_info.pSetLayouts = input_norm_layouts.data();
        check_vk(vkAllocateDescriptorSets(device, &input_norm_set_info, chain_input_norm_descriptor_sets.data()),
                 "vkAllocateDescriptorSets(chain input norm)");
        VkDescriptorSetAllocateInfo initial_norm_set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        initial_norm_set_info.descriptorPool = descriptor_pool;
        initial_norm_set_info.descriptorSetCount = 1;
        initial_norm_set_info.pSetLayouts = &descriptor_layout;
        check_vk(vkAllocateDescriptorSets(device, &initial_norm_set_info, &initial_norm_descriptor_set),
                 "vkAllocateDescriptorSets(initial norm)");
        std::array<VkDescriptorSetLayout, 4> final_layouts{
            descriptor_layout, descriptor_layout, descriptor_layout, descriptor_layout};
        std::array<VkDescriptorSet, 4> final_sets{};
        VkDescriptorSetAllocateInfo final_set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        final_set_info.descriptorPool = descriptor_pool;
        final_set_info.descriptorSetCount = static_cast<std::uint32_t>(final_sets.size());
        final_set_info.pSetLayouts = final_layouts.data();
        check_vk(vkAllocateDescriptorSets(device, &final_set_info, final_sets.data()),
                 "vkAllocateDescriptorSets(final decode)");
        final_norm_descriptor_set = final_sets[0];
        std::copy_n(final_sets.begin() + 1, logits_descriptor_sets.size(), logits_descriptor_sets.begin());
        VkDescriptorSetAllocateInfo attention_set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        attention_set_info.descriptorPool = descriptor_pool;
        std::array<VkDescriptorSetLayout, 40> attention_layouts{};
        attention_layouts.fill(attention_descriptor_layout);
        std::array<VkDescriptorSet, 40> attention_sets{};
        attention_set_info.descriptorSetCount = static_cast<std::uint32_t>(attention_sets.size());
        attention_set_info.pSetLayouts = attention_layouts.data();
        check_vk(vkAllocateDescriptorSets(device, &attention_set_info, attention_sets.data()),
                 "vkAllocateDescriptorSets(attention)");
        attention_descriptor_set = attention_sets[0];
        std::copy_n(attention_sets.begin() + 1, chain_attention_descriptor_sets.size(),
                    chain_attention_descriptor_sets.begin());
        staging = create_buffer(staging_capacity,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }

    ~Impl() { cleanup(); }

    void cleanup() noexcept {
        if (device != VK_NULL_HANDLE) vkDeviceWaitIdle(device);
        for (auto& [_, buffer] : weight_buffers) destroy_buffer(buffer);
        for (auto& cache : device_kv_caches) {
            destroy_buffer(cache.keys);
            destroy_buffer(cache.values);
        }
        destroy_buffer(staging);
        destroy_buffer(input);
        destroy_buffer(qkv_input_device);
        for (auto& buffer : chain_inputs) destroy_buffer(buffer);
        destroy_buffer(output);
        destroy_buffer(pair_output);
        destroy_buffer(logits_output);
        destroy_buffer(layer_trace);
        destroy_buffer(temporary);
        destroy_buffer(qkv_workspace);
        destroy_buffer(hidden_pair);
        destroy_buffer(norm_pair);
        if (device != VK_NULL_HANDLE) {
            if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
            if (prefill_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, prefill_pipeline, nullptr);
            if (silu_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, silu_pipeline, nullptr);
            if (attention_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, attention_pipeline, nullptr);
            if (qkv_transform_pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, qkv_transform_pipeline, nullptr);
            if (qkv_transform_prefill_pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, qkv_transform_prefill_pipeline, nullptr);
            if (residual_rms_pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, residual_rms_pipeline, nullptr);
            if (residual_rms_prefill_pipeline != VK_NULL_HANDLE)
                vkDestroyPipeline(device, residual_rms_prefill_pipeline, nullptr);
            if (pipeline_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (attention_pipeline_layout != VK_NULL_HANDLE)
                vkDestroyPipelineLayout(device, attention_pipeline_layout, nullptr);
            if (descriptor_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
            if (attention_descriptor_layout != VK_NULL_HANDLE)
                vkDestroyDescriptorSetLayout(device, attention_descriptor_layout, nullptr);
            if (command_pool != VK_NULL_HANDLE) vkDestroyCommandPool(device, command_pool, nullptr);
            if (submit_fence != VK_NULL_HANDLE) vkDestroyFence(device, submit_fence, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance != VK_NULL_HANDLE) vkDestroyInstance(instance, nullptr);
    }

    std::uint32_t find_memory_type(std::uint32_t mask, VkMemoryPropertyFlags required) const {
        for (std::uint32_t i = 0; i < memory_properties.memoryTypeCount; ++i) {
            if ((mask & (1u << i)) != 0 &&
                (memory_properties.memoryTypes[i].propertyFlags & required) == required) return i;
        }
        throw std::runtime_error("Vulkan nao encontrou tipo de memoria compativel");
    }

    Buffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                         VkMemoryPropertyFlags properties_required, bool map) {
        Buffer result;
        result.size = size;
        VkBufferCreateInfo buffer_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        buffer_info.size = size;
        buffer_info.usage = usage;
        buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        check_vk(vkCreateBuffer(device, &buffer_info, nullptr, &result.handle), "vkCreateBuffer");
        try {
            VkMemoryRequirements requirements{};
            vkGetBufferMemoryRequirements(device, result.handle, &requirements);
            result.allocation_size = requirements.size;
            VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
            allocation.allocationSize = requirements.size;
            allocation.memoryTypeIndex = find_memory_type(requirements.memoryTypeBits, properties_required);
            result.device_local = (memory_properties.memoryTypes[allocation.memoryTypeIndex].propertyFlags &
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0;
            check_vk(vkAllocateMemory(device, &allocation, nullptr, &result.memory), "vkAllocateMemory");
            check_vk(vkBindBufferMemory(device, result.handle, result.memory, 0), "vkBindBufferMemory");
            if (map) check_vk(vkMapMemory(device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), "vkMapMemory");
            if (result.device_local) {
                const auto allocation_size = static_cast<std::size_t>(result.allocation_size);
                if (allocation_size > std::numeric_limits<std::size_t>::max() - current_device_local_bytes)
                    throw std::overflow_error("contagem de alocacoes Vulkan excedeu limite");
                current_device_local_bytes += allocation_size;
                peak_device_local_bytes = std::max(peak_device_local_bytes, current_device_local_bytes);
            }
        } catch (...) {
            if (result.mapped) vkUnmapMemory(device, result.memory);
            if (result.memory != VK_NULL_HANDLE) vkFreeMemory(device, result.memory, nullptr);
            if (result.handle != VK_NULL_HANDLE) vkDestroyBuffer(device, result.handle, nullptr);
            throw;
        }
        return result;
    }

    void destroy_buffer(Buffer& buffer) noexcept {
        if (buffer.device_local) {
            const auto allocation_size = static_cast<std::size_t>(buffer.allocation_size);
            current_device_local_bytes = allocation_size <= current_device_local_bytes
                ? current_device_local_bytes - allocation_size : 0;
        }
        if (device != VK_NULL_HANDLE && buffer.mapped && buffer.memory != VK_NULL_HANDLE)
            vkUnmapMemory(device, buffer.memory);
        if (device != VK_NULL_HANDLE && buffer.handle != VK_NULL_HANDLE)
            vkDestroyBuffer(device, buffer.handle, nullptr);
        if (device != VK_NULL_HANDLE && buffer.memory != VK_NULL_HANDLE)
            vkFreeMemory(device, buffer.memory, nullptr);
        buffer = {};
    }

    void ensure_host_buffer(Buffer& buffer, VkDeviceSize needed) {
        if (buffer.size >= needed) return;
        destroy_buffer(buffer);
        buffer = create_buffer(needed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }

    void ensure_device_buffer(Buffer& buffer, VkDeviceSize needed,
                              VkBufferUsageFlags additional_usage = 0) {
        if (buffer.size >= needed) return;
        destroy_buffer(buffer);
        buffer = create_buffer(needed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | additional_usage,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
    }

    void begin_commands() {
        if (command_buffer_recording) return;
        check_vk(vkResetCommandBuffer(command_buffer, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check_vk(vkBeginCommandBuffer(command_buffer, &begin), "vkBeginCommandBuffer");
        command_buffer_recording = true;
    }

    void submit_commands(bool weight_upload = false) {
        check_vk(vkEndCommandBuffer(command_buffer), "vkEndCommandBuffer");
        command_buffer_recording = false;
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_buffer;
        check_vk(vkResetFences(device, 1, &submit_fence), "vkResetFences");
        check_vk(vkQueueSubmit(queue, 1, &submit, submit_fence), "vkQueueSubmit");
        ++queue_submissions;
        if (weight_upload || pending_weight_copies) ++weight_upload_submissions;
        check_vk(vkWaitForFences(device, 1, &submit_fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
        ++fence_waits;
        pending_weight_copies = false;
    }

    void record_weight_upload_barrier() {
        if (!pending_weight_copies) return;
        VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             1, &barrier, 0, nullptr, 0, nullptr);
    }

    void flush_pending_uploads_noexcept() noexcept {
        if (!command_buffer_recording || !pending_weight_copies) return;
        try { submit_commands(true); } catch (...) { command_buffer_recording = false; }
    }

    Buffer& ensure_weights(const std::byte* key, std::span<const std::byte> bytes) {
        if (const auto found = weight_buffers.find(key); found != weight_buffers.end()) return found->second;
        if (pending_weight_copies) submit_commands(true);
        if (rejected_weights.contains(key)) throw std::runtime_error("tensor ja marcado para fallback CPU");
        if (memory_budget_supported) {
            refresh_memory_budget();
            const auto safe_available = available_local_memory - available_local_memory / 4;
            if (bytes.size() > safe_available) {
                rejected_weights.emplace(key, true);
                throw std::runtime_error("orcamento Vulkan disponivel insuficiente para novo tensor");
            }
        }
        if (bytes.size() > effective_weight_budget - std::min(effective_weight_budget, resident_weight_bytes)) {
            rejected_weights.emplace(key, true);
            throw std::runtime_error("limite de cache de pesos Vulkan atingido");
        }
        Buffer buffer;
        try {
            buffer = create_buffer(bytes.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
            if (buffer.allocation_size > effective_weight_budget -
                    std::min(effective_weight_budget, resident_weight_bytes))
                throw std::runtime_error("alocacao Vulkan excede o limite de cache de pesos");
            auto* staging_data = static_cast<std::byte*>(staging.mapped);
            for (VkDeviceSize offset = 0; offset < bytes.size();) {
                const auto chunk = std::min<VkDeviceSize>(staging_capacity, bytes.size() - offset);
                std::memcpy(staging_data, bytes.data() + offset, static_cast<std::size_t>(chunk));
                begin_commands();
                VkBufferCopy copy{0, offset, chunk};
                vkCmdCopyBuffer(command_buffer, staging.handle, buffer.handle, 1, &copy);
                submit_commands(true);
                offset += chunk;
            }
            const auto inserted = weight_buffers.emplace(key, buffer).first;
            resident_weight_bytes += static_cast<std::size_t>(buffer.allocation_size);
            buffer = {};
            return inserted->second;
        } catch (...) {
            destroy_buffer(buffer);
            rejected_weights.emplace(key, true);
            throw;
        }
    }

    std::vector<Buffer*> ensure_weights_batch(std::span<const WeightUploadRequest> requests) {
        struct Pending {
            const std::byte* key{};
            std::span<const std::byte> bytes;
            Buffer buffer;
            VkDeviceSize staging_offset{};
            bool committed{};
        };
        std::vector<Pending> pending;
        pending.reserve(requests.size());
        std::size_t requested_bytes = 0;
        VkDeviceSize staging_bytes = 0;
        for (const auto& request : requests) {
            if (!request.key || request.bytes.empty()) throw std::runtime_error("solicitacao de upload Vulkan invalida");
            if (weight_buffers.contains(request.key)) continue;
            if (rejected_weights.contains(request.key)) throw std::runtime_error("tensor ja marcado para fallback CPU");
            if (std::any_of(pending.begin(), pending.end(), [&](const auto& item) { return item.key == request.key; }))
                continue;
            if (request.bytes.size() > std::numeric_limits<std::size_t>::max() - requested_bytes)
                throw std::runtime_error("overflow no lote de upload Vulkan");
            requested_bytes += request.bytes.size();
            const auto aligned = (staging_bytes + 3u) & ~VkDeviceSize{3u};
            if (request.bytes.size() > std::numeric_limits<VkDeviceSize>::max() - aligned)
                throw std::runtime_error("overflow no buffer staging Vulkan");
            staging_bytes = aligned + request.bytes.size();
            pending.push_back({request.key, request.bytes, {}, aligned});
        }

        const auto resolved_buffers = [&]() {
            std::vector<Buffer*> result;
            result.reserve(requests.size());
            for (const auto& request : requests) result.push_back(&weight_buffers.at(request.key));
            return result;
        };
        const auto upload_individually = [&]() {
            for (const auto& item : pending) ensure_weights(item.key, item.bytes);
            return resolved_buffers();
        };

        if (pending.empty()) return resolved_buffers();

        if (staging_bytes > staging_capacity) return upload_individually();

        try {
            if (memory_budget_supported) {
                refresh_memory_budget();
                const auto safe_available = available_local_memory - available_local_memory / 4;
                if (requested_bytes > safe_available) return upload_individually();
            }
            const auto remaining_budget = effective_weight_budget -
                std::min(effective_weight_budget, resident_weight_bytes);
            if (requested_bytes > remaining_budget) return upload_individually();

            if (pending_weight_copies) submit_commands(true);
            weight_buffers.reserve(weight_buffers.size() + pending.size());
            std::size_t allocated_bytes = 0;
            for (auto& item : pending) {
                item.buffer = create_buffer(item.bytes.size(),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                const auto allocation = static_cast<std::size_t>(item.buffer.allocation_size);
                if (allocation > remaining_budget - std::min(remaining_budget, allocated_bytes)) {
                    for (auto& allocated : pending) destroy_buffer(allocated.buffer);
                    return upload_individually();
                }
                allocated_bytes += allocation;
                std::memcpy(static_cast<std::byte*>(staging.mapped) + item.staging_offset,
                            item.bytes.data(), item.bytes.size());
            }

            begin_commands();
            for (const auto& item : pending) {
                VkBufferCopy copy{item.staging_offset, 0, item.bytes.size()};
                vkCmdCopyBuffer(command_buffer, staging.handle, item.buffer.handle, 1, &copy);
            }
            pending_weight_copies = true;

            for (auto& item : pending) {
                const auto allocation = static_cast<std::size_t>(item.buffer.allocation_size);
                weight_buffers.emplace(item.key, item.buffer);
                item.buffer = {};
                resident_weight_bytes += allocation;
                item.committed = true;
            }
        } catch (...) {
            flush_pending_uploads_noexcept();
            for (auto& item : pending) {
                if (item.committed) continue;
                destroy_buffer(item.buffer);
            }
            try { return upload_individually(); }
            catch (...) {
                for (const auto& item : pending)
                    if (!weight_buffers.contains(item.key)) rejected_weights.emplace(item.key, true);
                throw;
            }
        }

        return resolved_buffers();
    }

    std::optional<std::vector<float>> swiglu_down(
        const TensorInfo& gate, std::span<const std::byte> gate_bytes,
        const TensorInfo& up, std::span<const std::byte> up_bytes,
        const TensorInfo& down, std::span<const std::byte> down_bytes,
        std::span<const float> values, std::size_t token_count) {
        const auto rows_of = [](const TensorInfo& tensor, std::uint64_t& rows) {
            if (tensor.dimensions.size() < 2) return false;
            rows = 1;
            for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
                if (tensor.dimensions[i] == 0 || rows > UINT64_MAX / tensor.dimensions[i]) return false;
                rows *= tensor.dimensions[i];
            }
            return rows != 0 && rows <= UINT32_MAX;
        };
        const auto row_bytes = [](std::uint32_t type, std::size_t width) -> std::size_t {
            if ((type == 12 || type == 13 || type == 14) && width % 256 == 0)
                return width / 256 * (type == 12 ? 144 : type == 13 ? 176 : 210);
            return 0;
        };
        try {
            if (token_count == 0 || token_count > UINT32_MAX ||
                token_count > properties.limits.maxComputeWorkGroupCount[1]) return std::nullopt;
            if (gate.dimensions.size() < 2 || up.dimensions.size() < 2 || down.dimensions.size() < 2 ||
                gate.dimensions[0] == 0 || token_count > std::numeric_limits<std::size_t>::max() /
                    static_cast<std::size_t>(gate.dimensions[0]) ||
                values.size() != token_count * static_cast<std::size_t>(gate.dimensions[0]) ||
                gate.dimensions[0] != up.dimensions[0] ||
                gate.dimensions[1] != up.dimensions[1] || down.dimensions[0] != gate.dimensions[1] ||
                gate.type == 0 || up.type == 0 || down.type == 0)
                return std::nullopt;
            std::uint64_t gate_rows{}, up_rows{}, down_rows{};
            if (!rows_of(gate, gate_rows) || !rows_of(up, up_rows) || !rows_of(down, down_rows) ||
                gate_rows != up_rows || gate_rows > properties.limits.maxComputeWorkGroupCount[0] ||
                down_rows > properties.limits.maxComputeWorkGroupCount[0]) return std::nullopt;
            const auto intermediate = static_cast<std::size_t>(gate_rows);
            const auto input_width = values.size() / token_count;
            if (intermediate > UINT32_MAX || input_width > UINT32_MAX ||
                intermediate > SIZE_MAX / (2 * sizeof(float))) return std::nullopt;
            const auto gate_row_bytes = row_bytes(gate.type, input_width);
            const auto up_row_bytes = row_bytes(up.type, input_width);
            const auto down_row_bytes = row_bytes(down.type, intermediate);
            if (gate_row_bytes == 0 || up_row_bytes == 0 || down_row_bytes == 0 ||
                gate_rows > SIZE_MAX / gate_row_bytes || up_rows > SIZE_MAX / up_row_bytes ||
                down_rows > SIZE_MAX / down_row_bytes || gate_rows * gate_row_bytes > gate_bytes.size() ||
                up_rows * up_row_bytes > up_bytes.size() || down_rows * down_row_bytes > down_bytes.size() ||
                token_count > SIZE_MAX / (intermediate * 2 * sizeof(float)) ||
                down_rows > SIZE_MAX / sizeof(float) ||
                token_count > SIZE_MAX / (static_cast<std::size_t>(down_rows) * sizeof(float)))
                return std::nullopt;

            const VkDeviceSize input_size = values.size_bytes();
            const VkDeviceSize workspace_size = token_count * intermediate * 2 * sizeof(float);
            const VkDeviceSize result_size = token_count * down_rows * sizeof(float);
            if (input_size > properties.limits.maxStorageBufferRange ||
                workspace_size > properties.limits.maxStorageBufferRange ||
                result_size > properties.limits.maxStorageBufferRange ||
                (intermediate + 127) / 128 > properties.limits.maxComputeWorkGroupCount[0] ||
                down_rows > properties.limits.maxComputeWorkGroupCount[0])
                return std::nullopt;

            const std::array<WeightUploadRequest, 3> weight_requests{{
                {gate_bytes.data(), gate_bytes.first(gate_rows * gate_row_bytes)},
                {up_bytes.data(), up_bytes.first(up_rows * up_row_bytes)},
                {down_bytes.data(), down_bytes.first(down_rows * down_row_bytes)}}};
            ensure_host_buffer(input, input_size);
            ensure_host_buffer(output, result_size);
            ensure_device_buffer(temporary, workspace_size);
            std::memcpy(input.mapped, values.data(), static_cast<std::size_t>(input_size));
            const auto weight_buffers_batch = ensure_weights_batch(weight_requests);
            auto& gate_buffer = *weight_buffers_batch[0];
            auto& up_buffer = *weight_buffers_batch[1];
            auto& down_buffer = *weight_buffers_batch[2];

            const auto set_descriptors = [&](VkDescriptorSet set, Buffer& weights, VkDeviceSize weight_size,
                                             Buffer& input_buffer, VkDeviceSize input_range,
                                             Buffer& output_buffer, VkDeviceSize output_range) {
                VkDescriptorBufferInfo descriptors[3]{{weights.handle, 0, weight_size},
                    {input_buffer.handle, 0, input_range}, {output_buffer.handle, 0, output_range}};
                VkWriteDescriptorSet writes[3]{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[binding].dstSet = set;
                    writes[binding].dstBinding = binding;
                    writes[binding].descriptorCount = 1;
                    writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[binding].pBufferInfo = &descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
            };
            set_descriptors(descriptor_sets[0], gate_buffer, gate_rows * gate_row_bytes,
                            input, input_size, temporary, workspace_size);
            set_descriptors(descriptor_sets[1], up_buffer, up_rows * up_row_bytes,
                            input, input_size, temporary, workspace_size);
            set_descriptors(descriptor_sets[2], temporary, workspace_size,
                            input, input_size, output, result_size);
            set_descriptors(descriptor_sets[3], down_buffer, down_rows * down_row_bytes,
                            temporary, workspace_size, output, result_size);

            begin_commands();
            record_weight_upload_barrier();
            VkBufferMemoryBarrier input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            input_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            input_barrier.buffer = input.handle;
            input_barrier.offset = 0;
            input_barrier.size = input_size;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &input_barrier, 0, nullptr);

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            for (std::uint32_t projection = 0; projection < 2; ++projection) {
                const auto set = descriptor_sets[projection];
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &set, 0, nullptr);
                for (std::size_t token = 0; token < token_count; ++token) {
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(input_width), static_cast<std::uint32_t>(intermediate),
                        projection == 0 ? gate.type : up.type,
                        projection == 0 ? 0u : static_cast<std::uint32_t>(intermediate),
                        static_cast<std::uint32_t>(intermediate * 2), static_cast<std::uint32_t>(token_count),
                        static_cast<std::uint32_t>(token), static_cast<std::uint32_t>(input_width)};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(intermediate), 1, 1);
                }
            }

            VkBufferMemoryBarrier workspace_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            workspace_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            workspace_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            workspace_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            workspace_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            workspace_barrier.buffer = temporary.handle;
            workspace_barrier.offset = 0;
            workspace_barrier.size = workspace_size;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 0, nullptr, 1, &workspace_barrier, 0, nullptr);

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, silu_pipeline);
            const auto activation_set = descriptor_sets[2];
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &activation_set, 0, nullptr);
            const std::array<std::uint32_t, 4> activation_parameters{
                static_cast<std::uint32_t>(intermediate), static_cast<std::uint32_t>(token_count), 0, 0};
            vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(activation_parameters), activation_parameters.data());
            vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((intermediate + 127) / 128),
                          static_cast<std::uint32_t>(token_count), 1);

            workspace_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            workspace_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 0, nullptr, 1, &workspace_barrier, 0, nullptr);

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            const auto down_set = descriptor_sets[3];
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &down_set, 0, nullptr);
            for (std::size_t token = 0; token < token_count; ++token) {
                const std::array<std::uint32_t, 8> down_parameters{
                    static_cast<std::uint32_t>(intermediate), static_cast<std::uint32_t>(down_rows),
                    down.type, 0, static_cast<std::uint32_t>(down_rows), static_cast<std::uint32_t>(token_count),
                    static_cast<std::uint32_t>(token), static_cast<std::uint32_t>(intermediate * 2)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(down_parameters), down_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(down_rows), 1, 1);
            }

            VkBufferMemoryBarrier result_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            result_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            result_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            result_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            result_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            result_barrier.buffer = output.handle;
            result_barrier.offset = 0;
            result_barrier.size = result_size;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &result_barrier, 0, nullptr);
            submit_commands();

            std::vector<float> result(static_cast<std::size_t>(token_count * down_rows));
            std::memcpy(result.data(), output.mapped, static_cast<std::size_t>(result_size));
            return result;
        } catch (...) {
            flush_pending_uploads_noexcept();
            return std::nullopt;
        }
    }

    std::optional<std::vector<float>> matvec(const TensorInfo& tensor,
                                             std::span<const std::byte> bytes,
                                             std::span<const float> values) {
        if (tensor.type != 0 && tensor.type != 1 && tensor.type != 8 && tensor.type != 12 &&
            tensor.type != 13 && tensor.type != 14 && tensor.type != 30) return std::nullopt;
        if (tensor.dimensions.size() < 2) return std::nullopt;
        const auto width = static_cast<std::size_t>(tensor.dimensions[0]);
        std::uint64_t row_count64 = 1;
        for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) row_count64 *= tensor.dimensions[i];
        const auto block_width = tensor.type == 8 ? std::size_t{32} :
            (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) ? std::size_t{1} : std::size_t{256};
        if (width == 0 || width != values.size() || width % block_width != 0 || row_count64 > UINT32_MAX)
            return std::nullopt;
        const auto rows = static_cast<std::size_t>(row_count64);
        const auto row_bytes = tensor.type == 0 ? width * 4 :
            (tensor.type == 1 || tensor.type == 30) ? width * 2 :
            width / block_width * (tensor.type == 8 ? 34 : tensor.type == 12 ? 144 : tensor.type == 13 ? 176 : tensor.type == 14 ? 210 : 0);
        if (row_bytes == 0 || rows > bytes.size() / row_bytes) return std::nullopt;
        try {
            const auto input_bytes = values.size_bytes();
            const auto output_bytes = rows * sizeof(float);
            ensure_host_buffer(input, input_bytes);
            ensure_host_buffer(output, output_bytes);
            std::memcpy(input.mapped, values.data(), input_bytes);
            std::vector<float> result(rows);

            const VkDeviceSize max_range = properties.limits.maxStorageBufferRange;
            if (input_bytes > max_range || output_bytes > max_range) return std::nullopt;
            const VkDeviceSize alignment = std::max<VkDeviceSize>(1, properties.limits.minStorageBufferOffsetAlignment);
            const auto period = static_cast<std::size_t>(alignment / std::gcd<VkDeviceSize>(alignment, row_bytes));
            std::size_t rows_per_dispatch = static_cast<std::size_t>(max_range / row_bytes);
            rows_per_dispatch = std::min<std::size_t>(rows_per_dispatch,
                properties.limits.maxComputeWorkGroupCount[0]);
            rows_per_dispatch -= rows_per_dispatch % period;
            if (rows_per_dispatch == 0) return std::nullopt;

            const std::array<WeightUploadRequest, 1> upload_request{{
                {bytes.data(), bytes.first(rows * row_bytes)}}};
            auto& weight_buffer = *ensure_weights_batch(upload_request)[0];

            const auto chunk_count = (rows + rows_per_dispatch - 1) / rows_per_dispatch;
            for (std::size_t first_chunk = 0; first_chunk < chunk_count; first_chunk += descriptor_sets.size()) {
                const auto current_chunks = std::min(descriptor_sets.size(), chunk_count - first_chunk);
                std::array<std::size_t, 3> base_rows{};
                std::array<std::size_t, 3> row_counts{};
                for (std::size_t slot = 0; slot < current_chunks; ++slot) {
                    const auto base_row = (first_chunk + slot) * rows_per_dispatch;
                    const auto count = std::min(rows_per_dispatch, rows - base_row);
                    base_rows[slot] = base_row;
                    row_counts[slot] = count;
                    const VkDeviceSize weight_offset = base_row * row_bytes;
                    const VkDeviceSize weight_range = count * row_bytes;
                    VkDescriptorBufferInfo descriptors[3]{{weight_buffer.handle, weight_offset, weight_range},
                        {input.handle, 0, input_bytes}, {output.handle, 0, output_bytes}};
                    VkWriteDescriptorSet writes[3]{};
                    for (std::uint32_t i = 0; i < 3; ++i) {
                        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[i].dstSet = descriptor_sets[slot];
                        writes[i].dstBinding = i;
                        writes[i].descriptorCount = 1;
                        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writes[i].pBufferInfo = &descriptors[i];
                    }
                    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
                }
                begin_commands();
                record_weight_upload_barrier();
                VkBufferMemoryBarrier input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                input_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                input_barrier.buffer = input.handle;
                input_barrier.offset = 0;
                input_barrier.size = input_bytes;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 1, &input_barrier, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                for (std::size_t slot = 0; slot < current_chunks; ++slot) {
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &descriptor_sets[slot], 0, nullptr);
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(row_counts[slot]),
                        static_cast<std::uint32_t>(tensor.type), static_cast<std::uint32_t>(base_rows[slot]),
                        static_cast<std::uint32_t>(row_counts[slot]), 1, 0,
                        static_cast<std::uint32_t>(width)};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(row_counts[slot]), 1, 1);
                }
                VkBufferMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.buffer = output.handle;
                output_barrier.offset = base_rows[0] * sizeof(float);
                output_barrier.size = (base_rows[current_chunks - 1] + row_counts[current_chunks - 1] - base_rows[0]) * sizeof(float);
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1, &output_barrier, 0, nullptr);
                submit_commands();
            }
            std::memcpy(result.data(), output.mapped, output_bytes);
            return result;
        } catch (...) {
            flush_pending_uploads_noexcept();
            return std::nullopt;
        }
    }

    std::optional<std::vector<std::vector<float>>> matvec_batch(
        std::span<const VulkanMatVecRequest> requests,
        std::span<const float> values) {
        if (requests.empty() || requests.size() > 3) return std::nullopt;

        struct Work {
            const TensorInfo* tensor{};
            Buffer* weights{};
            std::size_t width{};
            std::size_t rows{};
            std::size_t row_bytes{};
            std::size_t output_base{};
        };
        std::vector<Work> work;
        work.reserve(requests.size());
        std::vector<WeightUploadRequest> upload_requests;
        upload_requests.reserve(requests.size());
        std::size_t total_rows = 0;
        const VkDeviceSize max_range = properties.limits.maxStorageBufferRange;

        try {
            for (const auto& request : requests) {
                if (!request.tensor) return std::nullopt;
                const auto& tensor = *request.tensor;
                if ((tensor.type != 0 && tensor.type != 1 && tensor.type != 8 && tensor.type != 12 &&
                     tensor.type != 13 && tensor.type != 14 && tensor.type != 30) || tensor.dimensions.size() < 2 ||
                    tensor.dimensions[0] > std::numeric_limits<std::size_t>::max()) return std::nullopt;
                const auto width = static_cast<std::size_t>(tensor.dimensions[0]);
                const auto block_width = tensor.type == 8 ? std::size_t{32} :
                    (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) ? std::size_t{1} : std::size_t{256};
                if (width == 0 || width != values.size() || width % block_width != 0) return std::nullopt;

                std::uint64_t rows64 = 1;
                for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
                    if (tensor.dimensions[i] != 0 && rows64 > UINT64_MAX / tensor.dimensions[i])
                        return std::nullopt;
                    rows64 *= tensor.dimensions[i];
                }
                if (rows64 == 0 || rows64 > UINT32_MAX || rows64 > properties.limits.maxComputeWorkGroupCount[0] ||
                    rows64 > std::numeric_limits<std::size_t>::max()) return std::nullopt;
                const auto rows = static_cast<std::size_t>(rows64);
                const auto row_bytes = tensor.type == 0 ? width * 4 :
                    (tensor.type == 1 || tensor.type == 30) ? width * 2 :
                    width / block_width * (tensor.type == 8 ? 34 : tensor.type == 12 ? 144 : tensor.type == 13 ? 176 : tensor.type == 14 ? 210 : 0);
                if (row_bytes == 0) return std::nullopt;
                if (rows > std::numeric_limits<std::size_t>::max() / row_bytes ||
                    rows * row_bytes > request.weights.size() || rows * row_bytes > max_range ||
                    rows > std::numeric_limits<std::size_t>::max() - total_rows) return std::nullopt;

                upload_requests.push_back({request.weights.data(), request.weights.first(rows * row_bytes)});
                work.push_back({&tensor, nullptr, width, rows, row_bytes, total_rows});
                total_rows += rows;
            }

            if (values.size_bytes() > max_range || total_rows > max_range / sizeof(float) || total_rows > UINT32_MAX)
                return std::nullopt;
            const auto input_bytes = values.size_bytes();
            const auto output_bytes = total_rows * sizeof(float);
            ensure_host_buffer(input, input_bytes);
            ensure_host_buffer(output, output_bytes);
            std::memcpy(input.mapped, values.data(), input_bytes);

            const auto uploaded_weights = ensure_weights_batch(upload_requests);
            for (std::size_t i = 0; i < work.size(); ++i) work[i].weights = uploaded_weights[i];

            for (std::size_t index = 0; index < work.size(); ++index) {
                const auto& item = work[index];
                const VkDescriptorBufferInfo descriptors[3]{
                    {item.weights->handle, 0, item.rows * item.row_bytes},
                    {input.handle, 0, input_bytes},
                    {output.handle, 0, output_bytes}};
                VkWriteDescriptorSet writes[3]{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[binding].dstSet = descriptor_sets[index];
                    writes[binding].dstBinding = binding;
                    writes[binding].descriptorCount = 1;
                    writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[binding].pBufferInfo = &descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
            }

            begin_commands();
            record_weight_upload_barrier();
            VkBufferMemoryBarrier input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            input_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            input_barrier.buffer = input.handle;
            input_barrier.offset = 0;
            input_barrier.size = input_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &input_barrier, 0, nullptr);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            for (std::size_t index = 0; index < work.size(); ++index) {
                const auto& item = work[index];
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[index], 0, nullptr);
                const std::array<std::uint32_t, 8> parameters{
                    static_cast<std::uint32_t>(item.width), static_cast<std::uint32_t>(item.rows),
                    static_cast<std::uint32_t>(item.tensor->type), static_cast<std::uint32_t>(item.output_base),
                    static_cast<std::uint32_t>(total_rows), 1, 0,
                    static_cast<std::uint32_t>(item.width)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(parameters), parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(item.rows), 1, 1);
            }
            VkBufferMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            output_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.buffer = output.handle;
            output_barrier.offset = 0;
            output_barrier.size = output_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &output_barrier, 0, nullptr);
            submit_commands();

            std::vector<std::vector<float>> results;
            results.reserve(work.size());
            const auto* output_values = static_cast<const float*>(output.mapped);
            for (const auto& item : work)
                results.emplace_back(output_values + item.output_base, output_values + item.output_base + item.rows);
            return results;
        } catch (...) {
            flush_pending_uploads_noexcept();
            return std::nullopt;
        }
    }

    std::optional<std::vector<std::vector<float>>> matvec_token_batch(
        std::span<const VulkanMatVecRequest> requests,
        std::span<const float> token_major_values,
        std::size_t token_count,
        std::size_t input_width) {
        if (requests.empty() || requests.size() > 3 || token_count == 0 || input_width == 0 ||
            input_width >= 0x80000000u ||
            token_count > UINT32_MAX || token_count > properties.limits.maxComputeWorkGroupCount[1] ||
            token_count > std::numeric_limits<std::size_t>::max() / input_width ||
            token_count * input_width != token_major_values.size()) return std::nullopt;

        struct Work {
            const TensorInfo* tensor{};
            Buffer* weights{};
            std::size_t rows{};
            std::size_t row_bytes{};
            std::size_t output_base{};
        };
        std::vector<Work> work;
        work.reserve(requests.size());
        std::vector<WeightUploadRequest> upload_requests;
        upload_requests.reserve(requests.size());
        std::size_t total_rows = 0;
        const auto max_range = static_cast<std::size_t>(properties.limits.maxStorageBufferRange);

        try {
            if (token_major_values.size_bytes() > max_range) return std::nullopt;
            for (const auto& request : requests) {
                if (!request.tensor) return std::nullopt;
                const auto& tensor = *request.tensor;
                if ((tensor.type != 0 && tensor.type != 1 && tensor.type != 8 && tensor.type != 12 &&
                     tensor.type != 13 && tensor.type != 14 && tensor.type != 30) || tensor.dimensions.size() < 2 ||
                    tensor.dimensions[0] > std::numeric_limits<std::size_t>::max()) return std::nullopt;
                const auto width = static_cast<std::size_t>(tensor.dimensions[0]);
                const auto block_width = tensor.type == 8 ? std::size_t{32} :
                    (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) ? std::size_t{1} : std::size_t{256};
                if (width != input_width || width % block_width != 0) return std::nullopt;

                std::uint64_t rows64 = 1;
                for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) {
                    if (tensor.dimensions[i] != 0 && rows64 > UINT64_MAX / tensor.dimensions[i])
                        return std::nullopt;
                    rows64 *= tensor.dimensions[i];
                }
                if (rows64 == 0 || rows64 > UINT32_MAX ||
                    rows64 > properties.limits.maxComputeWorkGroupCount[0] ||
                    rows64 > std::numeric_limits<std::size_t>::max()) return std::nullopt;
                const auto rows = static_cast<std::size_t>(rows64);
                const auto row_bytes = tensor.type == 0 ? width * 4 :
                    (tensor.type == 1 || tensor.type == 30) ? width * 2 :
                    width / block_width * (tensor.type == 8 ? 34 : tensor.type == 12 ? 144 : tensor.type == 13 ? 176 : 210);
                if (row_bytes == 0 || rows > std::numeric_limits<std::size_t>::max() / row_bytes ||
                    rows * row_bytes > request.weights.size() || rows * row_bytes > max_range ||
                    rows > std::numeric_limits<std::size_t>::max() - total_rows) return std::nullopt;

                upload_requests.push_back({request.weights.data(), request.weights.first(rows * row_bytes)});
                work.push_back({&tensor, nullptr, rows, row_bytes, total_rows});
                total_rows += rows;
            }
            if (total_rows == 0 || token_count > max_range / sizeof(float) / total_rows ||
                token_count * total_rows > UINT32_MAX) return std::nullopt;
            const auto output_values_count = token_count * total_rows;
            const auto input_bytes = token_major_values.size_bytes();
            const auto output_bytes = output_values_count * sizeof(float);
            ensure_host_buffer(input, input_bytes);
            ensure_host_buffer(output, output_bytes);
            std::memcpy(input.mapped, token_major_values.data(), input_bytes);

            const auto uploaded_weights = ensure_weights_batch(upload_requests);
            for (std::size_t i = 0; i < work.size(); ++i) work[i].weights = uploaded_weights[i];

            for (std::size_t index = 0; index < work.size(); ++index) {
                const auto& item = work[index];
                const VkDescriptorBufferInfo descriptors[3]{
                    {item.weights->handle, 0, item.rows * item.row_bytes},
                    {input.handle, 0, input_bytes},
                    {output.handle, 0, output_bytes}};
                VkWriteDescriptorSet writes[3]{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[binding].dstSet = descriptor_sets[index];
                    writes[binding].dstBinding = binding;
                    writes[binding].descriptorCount = 1;
                    writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[binding].pBufferInfo = &descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
            }

            begin_commands();
            record_weight_upload_barrier();
            VkBufferMemoryBarrier input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            input_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            input_barrier.buffer = input.handle;
            input_barrier.offset = 0;
            input_barrier.size = input_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &input_barrier, 0, nullptr);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, prefill_pipeline);
            for (std::size_t index = 0; index < work.size(); ++index) {
                const auto& item = work[index];
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[index], 0, nullptr);
                const std::array<std::uint32_t, 8> parameters{
                    static_cast<std::uint32_t>(input_width), static_cast<std::uint32_t>(item.rows),
                    static_cast<std::uint32_t>(item.tensor->type), static_cast<std::uint32_t>(item.output_base),
                    static_cast<std::uint32_t>(total_rows), static_cast<std::uint32_t>(token_count), 0,
                    static_cast<std::uint32_t>(input_width) | 0x80000000u};
                const auto token_tiles = (token_count + YNIX_PREFILL_TOKEN_TILE_WIDTH - 1) / YNIX_PREFILL_TOKEN_TILE_WIDTH;
                const auto max_tiles_per_dispatch = static_cast<std::size_t>(properties.limits.maxComputeWorkGroupCount[1]);
                for (std::size_t first_tile = 0; first_tile < token_tiles; first_tile += max_tiles_per_dispatch) {
                    auto tile_parameters = parameters;
                    tile_parameters[6] = static_cast<std::uint32_t>(first_tile);
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(tile_parameters), tile_parameters.data());
                    const auto tile_count = std::min(max_tiles_per_dispatch, token_tiles - first_tile);
                    const auto row_tiles = (item.rows + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE;
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(row_tiles),
                                  static_cast<std::uint32_t>(tile_count), 1);
                }
            }
            VkBufferMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            output_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.buffer = output.handle;
            output_barrier.offset = 0;
            output_barrier.size = output_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                 0, 0, nullptr, 1, &output_barrier, 0, nullptr);
            submit_commands();

            std::vector<std::vector<float>> results(work.size());
            const auto* output_values = static_cast<const float*>(output.mapped);
            for (std::size_t i = 0; i < work.size(); ++i) {
                results[i].resize(token_count * work[i].rows);
                for (std::size_t token = 0; token < token_count; ++token)
                    std::copy_n(output_values + token * total_rows + work[i].output_base, work[i].rows,
                                results[i].data() + token * work[i].rows);
            }
            return results;
        } catch (...) {
            flush_pending_uploads_noexcept();
            return std::nullopt;
        }
    }

    std::optional<std::vector<float>> attention_output_batch(
        std::size_t layer, std::size_t position, std::size_t max_context, std::size_t token_count,
        std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
        std::span<const float> queries, std::span<const float> keys, std::span<const float> values,
        const TensorInfo& output_tensor, std::span<const std::byte> output_weights,
        const VulkanFfnRequest* ffn) {
        if (query_heads == 0 || kv_heads == 0 || head_dimension == 0 || query_heads % kv_heads != 0 ||
            token_count == 0 || token_count > max_vulkan_prefill_token_batch || max_context == 0 || max_context > 4096 ||
            position > max_context || token_count > max_context - position ||
            properties.limits.maxComputeSharedMemorySize < 4096u * sizeof(float) + 128u * sizeof(float) + 2u * sizeof(float) ||
            query_heads > properties.limits.maxComputeWorkGroupCount[0] ||
            token_count > properties.limits.maxComputeWorkGroupCount[1] ||
            query_heads > std::numeric_limits<std::size_t>::max() / head_dimension ||
            query_heads * head_dimension > std::numeric_limits<std::size_t>::max() / token_count ||
            kv_heads > std::numeric_limits<std::size_t>::max() / head_dimension ||
            kv_heads * head_dimension > std::numeric_limits<std::size_t>::max() / token_count)
            return std::nullopt;
        const auto query_width = query_heads * head_dimension;
        const auto kv_width = kv_heads * head_dimension;
        if (queries.size() != query_width * token_count || keys.size() != kv_width * token_count ||
            values.size() != kv_width * token_count ||
            kv_width > std::numeric_limits<std::size_t>::max() / max_context / sizeof(float))
            return std::nullopt;
        if (output_tensor.dimensions.size() < 2 || output_tensor.dimensions[0] != query_width ||
            (output_tensor.type != 0 && output_tensor.type != 1 && output_tensor.type != 8 &&
             output_tensor.type != 12 && output_tensor.type != 13 && output_tensor.type != 14 &&
             output_tensor.type != 30)) return std::nullopt;
        const auto block_width = output_tensor.type == 8 ? std::size_t{32} :
            (output_tensor.type == 0 || output_tensor.type == 1 || output_tensor.type == 30)
                ? std::size_t{1} : std::size_t{256};
        if (query_width % block_width != 0) return std::nullopt;
        std::uint64_t rows64 = 1;
        for (std::size_t i = 1; i < output_tensor.dimensions.size(); ++i) {
            if (output_tensor.dimensions[i] == 0 || rows64 > UINT64_MAX / output_tensor.dimensions[i])
                return std::nullopt;
            rows64 *= output_tensor.dimensions[i];
        }
        if (rows64 == 0 || rows64 > UINT32_MAX || rows64 > properties.limits.maxComputeWorkGroupCount[0])
            return std::nullopt;
        const auto rows = static_cast<std::size_t>(rows64);
        const auto row_bytes = output_tensor.type == 0 ? query_width * 4 :
            (output_tensor.type == 1 || output_tensor.type == 30) ? query_width * 2 :
            query_width / block_width * (output_tensor.type == 8 ? 34 : output_tensor.type == 12 ? 144 :
                                         output_tensor.type == 13 ? 176 : 210);
        if (row_bytes == 0 || rows > output_weights.size() / row_bytes ||
            rows * row_bytes > properties.limits.maxStorageBufferRange ||
            rows > properties.limits.maxStorageBufferRange / sizeof(float)) return std::nullopt;
        const auto query_width_bytes = query_width * sizeof(float);
        const auto kv_width_bytes = kv_width * sizeof(float);
        if (query_width_bytes > std::numeric_limits<std::size_t>::max() / token_count ||
            kv_width_bytes > std::numeric_limits<std::size_t>::max() / token_count / 2 ||
            rows > std::numeric_limits<std::size_t>::max() / token_count ||
            rows * token_count > properties.limits.maxStorageBufferRange / sizeof(float))
            return std::nullopt;
        const auto query_bytes = query_width_bytes * token_count;
        const auto kv_bytes = kv_width_bytes * token_count;
        if (query_bytes > properties.limits.maxStorageBufferRange ||
            kv_bytes > (properties.limits.maxStorageBufferRange - query_bytes) / 2)
            return std::nullopt;
        const auto input_bytes = query_bytes + 2 * kv_bytes;

        std::array<std::size_t, 3> ffn_rows{};
        std::array<std::size_t, 3> ffn_row_bytes{};
        std::size_t intermediate_width = 0;
        const auto output_values = rows * token_count;
        if (ffn) {
            if (ffn->residual.size() != output_values || ffn->norm_weights.size() != rows ||
                !(ffn->rms_norm_epsilon > 0.0f) ||
                output_values > std::numeric_limits<std::size_t>::max() / (2 * sizeof(float)))
                return std::nullopt;
            for (std::size_t index = 0; index < ffn->projections.size(); ++index) {
                const auto& request = ffn->projections[index];
                if (!request.tensor || request.tensor->dimensions.size() < 2 ||
                    (request.tensor->type != 0 && request.tensor->type != 1 && request.tensor->type != 8 &&
                     request.tensor->type != 12 && request.tensor->type != 13 &&
                     request.tensor->type != 14 && request.tensor->type != 30)) return std::nullopt;
                const auto& tensor = *request.tensor;
                std::uint64_t rows64 = 1;
                for (std::size_t dim = 1; dim < tensor.dimensions.size(); ++dim) {
                    if (tensor.dimensions[dim] == 0 || rows64 > UINT64_MAX / tensor.dimensions[dim])
                        return std::nullopt;
                    rows64 *= tensor.dimensions[dim];
                }
                if (rows64 == 0 || rows64 > UINT32_MAX ||
                    rows64 > properties.limits.maxComputeWorkGroupCount[0] ||
                    rows64 > std::numeric_limits<std::size_t>::max()) return std::nullopt;
                if (index < 2) {
                    if (tensor.dimensions[0] != rows) return std::nullopt;
                    if (intermediate_width == 0) intermediate_width = static_cast<std::size_t>(rows64);
                    else if (intermediate_width != rows64) return std::nullopt;
                } else if (tensor.dimensions[0] != intermediate_width || rows64 != rows) {
                    return std::nullopt;
                }
                const auto input_width = index < 2 ? rows : intermediate_width;
                const auto input_block_width = tensor.type == 8 ? std::size_t{32} :
                    (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) ? std::size_t{1} : std::size_t{256};
                if (input_width == 0 || input_width % input_block_width != 0) return std::nullopt;
                const auto row_bytes = tensor.type == 0 ? input_width * 4 :
                    (tensor.type == 1 || tensor.type == 30) ? input_width * 2 :
                    input_width / input_block_width * (tensor.type == 8 ? 34 : tensor.type == 12 ? 144 :
                                                       tensor.type == 13 ? 176 : 210);
                if (row_bytes == 0 || rows64 > request.weights.size() / row_bytes ||
                    rows64 * row_bytes > properties.limits.maxStorageBufferRange) return std::nullopt;
                ffn_rows[index] = static_cast<std::size_t>(rows64);
                ffn_row_bytes[index] = row_bytes;
            }
            if (intermediate_width == 0 ||
                intermediate_width > UINT32_MAX / 2u ||
                intermediate_width > std::numeric_limits<std::size_t>::max() / token_count / (2 * sizeof(float)) ||
                token_count * intermediate_width * 2 * sizeof(float) > properties.limits.maxStorageBufferRange)
                return std::nullopt;
        }
        const auto ffn_workspace_bytes = ffn ? token_count * intermediate_width * 2 * sizeof(float) : 0;
        const auto residual_workspace_bytes = ffn ? output_values * 2 * sizeof(float) : 0;
        if (ffn && (residual_workspace_bytes > properties.limits.maxStorageBufferRange ||
                    input_bytes > std::numeric_limits<std::size_t>::max() -
                        (output_values + rows) * sizeof(float) ||
                    input_bytes + (output_values + rows) * sizeof(float) > properties.limits.maxStorageBufferRange))
            return std::nullopt;
        const auto host_input_bytes = input_bytes + (ffn ? output_values + rows : 0) * sizeof(float);

        try {
            if (device_kv_caches.size() <= layer) device_kv_caches.resize(layer + 1);
            auto& cache = device_kv_caches[layer];
            if (cache.disabled || cache.length != position) return std::nullopt;
            // Growing a cache mid-sequence would need to preserve its prefix.
            // The runtime fixes this capacity before prefill; decline unusual
            // direct calls instead of silently dropping earlier K/V entries.
            if (cache.capacity < max_context && position != 0) return std::nullopt;
            std::array<WeightUploadRequest, 4> upload_requests{};
            upload_requests[0] = {output_weights.data(), output_weights.first(rows * row_bytes)};
            if (ffn) for (std::size_t index = 0; index < ffn->projections.size(); ++index)
                upload_requests[index + 1] = {ffn->projections[index].weights.data(),
                    ffn->projections[index].weights.first(ffn_rows[index] * ffn_row_bytes[index])};
            std::size_t required_weight_bytes = 0;
            const auto upload_count = ffn ? upload_requests.size() : std::size_t{1};
            for (std::size_t index = 0; index < upload_count; ++index) {
                const auto& request = upload_requests[index];
                if (weight_buffers.contains(request.key)) continue;
                if (rejected_weights.contains(request.key) ||
                    request.bytes.size() > effective_weight_budget -
                        std::min(effective_weight_budget, resident_weight_bytes + required_weight_bytes))
                    return std::nullopt;
                if (request.bytes.size() > std::numeric_limits<std::size_t>::max() - required_weight_bytes)
                    return std::nullopt;
                required_weight_bytes += request.bytes.size();
            }
            const auto kv_buffer_bytes = max_context * kv_width * sizeof(float);
            if (kv_buffer_bytes > properties.limits.maxStorageBufferRange) return std::nullopt;
            if (cache.capacity < max_context) {
                // The request already validated prompt + max_tokens against the
                // model context. Size the device cache for that request instead
                // of reserving the model's full maximum on every layer.
                destroy_buffer(cache.keys);
                destroy_buffer(cache.values);
                cache.capacity = 0;
                if (memory_budget_supported) refresh_memory_budget();
                const auto available = memory_budget_supported ? available_local_memory :
                    (local_memory > current_device_local_bytes ? local_memory - current_device_local_bytes : 0);
                const auto safe_available = available - available / 4;
                if (kv_buffer_bytes > safe_available / 2) {
                    cache.disabled = true;
                    return std::nullopt;
                }
                cache.keys = create_buffer(kv_buffer_bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                cache.values = create_buffer(kv_buffer_bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                cache.capacity = max_context;
            }
            const auto attention_bytes = query_bytes;
            const auto output_bytes = output_values * sizeof(float);
            ensure_host_buffer(input, host_input_bytes);
            ensure_host_buffer(output, output_bytes);
            if (ffn) {
                ensure_device_buffer(temporary, std::max(attention_bytes, ffn_workspace_bytes));
                ensure_device_buffer(qkv_workspace, residual_workspace_bytes);
                ensure_host_buffer(pair_output, output_bytes);
            } else {
                ensure_device_buffer(temporary, attention_bytes);
            }
            auto* mapped = static_cast<float*>(input.mapped);
            std::memcpy(mapped, queries.data(), query_bytes);
            std::memcpy(reinterpret_cast<std::byte*>(mapped) + query_bytes, keys.data(), kv_bytes);
            std::memcpy(reinterpret_cast<std::byte*>(mapped) + query_bytes + kv_bytes, values.data(), kv_bytes);
            if (ffn) {
                std::memcpy(reinterpret_cast<std::byte*>(mapped) + input_bytes,
                            ffn->residual.data(), output_values * sizeof(float));
                std::memcpy(reinterpret_cast<std::byte*>(mapped) + input_bytes + output_values * sizeof(float),
                            ffn->norm_weights.data(), rows * sizeof(float));
            }
            const auto weight_buffers_for_work = ensure_weights_batch(
                std::span<const WeightUploadRequest>(upload_requests.data(), upload_count));
            auto& weight_buffer = *weight_buffers_for_work[0];

            const VkDescriptorBufferInfo attention_descriptors[4]{
                {input.handle, 0, query_bytes},
                {cache.keys.handle, 0, (position + token_count) * kv_width_bytes},
                {cache.values.handle, 0, (position + token_count) * kv_width_bytes},
                {temporary.handle, 0, attention_bytes}};
            VkWriteDescriptorSet attention_writes[4]{};
            for (std::uint32_t binding = 0; binding < 4; ++binding) {
                attention_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                attention_writes[binding].dstSet = attention_descriptor_set;
                attention_writes[binding].dstBinding = binding;
                attention_writes[binding].descriptorCount = 1;
                attention_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                attention_writes[binding].pBufferInfo = &attention_descriptors[binding];
            }
            vkUpdateDescriptorSets(device, 4, attention_writes, 0, nullptr);
            const VkDescriptorBufferInfo projection_descriptors[3]{
                {weight_buffer.handle, 0, rows * row_bytes},
                {temporary.handle, 0, query_bytes},
                {output.handle, 0, output_bytes}};
            VkWriteDescriptorSet projection_writes[3]{};
            for (std::uint32_t binding = 0; binding < 3; ++binding) {
                projection_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                projection_writes[binding].dstSet = descriptor_sets[0];
                projection_writes[binding].dstBinding = binding;
                projection_writes[binding].descriptorCount = 1;
                projection_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                projection_writes[binding].pBufferInfo = &projection_descriptors[binding];
            }
            vkUpdateDescriptorSets(device, 3, projection_writes, 0, nullptr);

            if (ffn) {
                const auto set_projection = [&](VkDescriptorSet set, const WeightUploadRequest& request,
                                                Buffer& activation, VkDeviceSize activation_offset,
                                                VkDeviceSize activation_range, Buffer& destination,
                                                VkDeviceSize destination_range) {
                    const auto found = weight_buffers.find(request.key);
                    if (found == weight_buffers.end()) throw std::runtime_error("missing fused prefill weight buffer");
                    const VkDescriptorBufferInfo descriptors[3]{
                        {found->second.handle, 0, request.bytes.size()},
                        {activation.handle, activation_offset, activation_range},
                        {destination.handle, 0, destination_range}};
                    VkWriteDescriptorSet writes[3]{};
                    for (std::uint32_t binding = 0; binding < 3; ++binding) {
                        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[binding].dstSet = set;
                        writes[binding].dstBinding = binding;
                        writes[binding].descriptorCount = 1;
                        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writes[binding].pBufferInfo = &descriptors[binding];
                    }
                    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
                };
                const auto hidden_bytes = output_values * sizeof(float);
                const auto normalized_offset = hidden_bytes;
                set_projection(descriptor_sets[1], upload_requests[1], qkv_workspace, normalized_offset,
                               hidden_bytes, temporary, ffn_workspace_bytes);
                set_projection(descriptor_sets[2], upload_requests[2], qkv_workspace, normalized_offset,
                               hidden_bytes, temporary, ffn_workspace_bytes);
                set_projection(descriptor_sets[3], upload_requests[3], temporary, 0,
                               ffn_workspace_bytes, output, output_bytes);

                const VkDescriptorBufferInfo norm_descriptors[4]{
                    {output.handle, 0, output_bytes},
                    {input.handle, 0, host_input_bytes},
                    {qkv_workspace.handle, 0, residual_workspace_bytes},
                    {qkv_workspace.handle, 0, residual_workspace_bytes}};
                VkWriteDescriptorSet norm_writes[4]{};
                for (std::uint32_t binding = 0; binding < 4; ++binding) {
                    norm_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    norm_writes[binding].dstSet = descriptor_sets[4];
                    norm_writes[binding].dstBinding = binding;
                    norm_writes[binding].descriptorCount = 1;
                    norm_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    norm_writes[binding].pBufferInfo = &norm_descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 4, norm_writes, 0, nullptr);
                const VkDescriptorBufferInfo add_descriptors[4]{
                    {output.handle, 0, output_bytes},
                    {input.handle, 0, host_input_bytes},
                    {pair_output.handle, 0, output_bytes},
                    {qkv_workspace.handle, 0, residual_workspace_bytes}};
                VkWriteDescriptorSet add_writes[4]{};
                for (std::uint32_t binding = 0; binding < 4; ++binding) {
                    add_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    add_writes[binding].dstSet = descriptor_sets[5];
                    add_writes[binding].dstBinding = binding;
                    add_writes[binding].descriptorCount = 1;
                    add_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    add_writes[binding].pBufferInfo = &add_descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 4, add_writes, 0, nullptr);
                const VkDescriptorBufferInfo activation_descriptors[3]{
                    {temporary.handle, 0, ffn_workspace_bytes},
                    {input.handle, 0, host_input_bytes},
                    {pair_output.handle, 0, output_bytes}};
                VkWriteDescriptorSet activation_writes[3]{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    activation_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    activation_writes[binding].dstSet = descriptor_sets[8];
                    activation_writes[binding].dstBinding = binding;
                    activation_writes[binding].descriptorCount = 1;
                    activation_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    activation_writes[binding].pBufferInfo = &activation_descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 3, activation_writes, 0, nullptr);
            }

            const VkBufferCopy key_copy{query_bytes, position * kv_width_bytes, kv_bytes};
            const VkBufferCopy value_copy{query_bytes + kv_bytes, position * kv_width_bytes, kv_bytes};
            begin_commands();
            vkCmdCopyBuffer(command_buffer, input.handle, cache.keys.handle, 1, &key_copy);
            vkCmdCopyBuffer(command_buffer, input.handle, cache.values.handle, 1, &value_copy);
            VkMemoryBarrier copy_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            copy_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            copy_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer,
                VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &copy_barrier, 0, nullptr, 0, nullptr);
            record_weight_upload_barrier();
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, attention_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, attention_pipeline_layout,
                                    0, 1, &attention_descriptor_set, 0, nullptr);
            const std::array<std::uint32_t, 5> attention_parameters{
                static_cast<std::uint32_t>(query_heads), static_cast<std::uint32_t>(kv_heads),
                static_cast<std::uint32_t>(head_dimension), static_cast<std::uint32_t>(position),
                static_cast<std::uint32_t>(token_count)};
            vkCmdPushConstants(command_buffer, attention_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(attention_parameters), attention_parameters.data());
            vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(query_heads),
                          static_cast<std::uint32_t>(token_count), 1);
            VkMemoryBarrier attention_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            attention_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            attention_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &attention_barrier, 0, nullptr, 0, nullptr);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, prefill_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &descriptor_sets[0], 0, nullptr);
            const auto token_tiles = (token_count + YNIX_PREFILL_TOKEN_TILE_WIDTH - 1) / YNIX_PREFILL_TOKEN_TILE_WIDTH;
            const auto max_tiles_per_dispatch = static_cast<std::size_t>(properties.limits.maxComputeWorkGroupCount[1]);
            for (std::size_t first_tile = 0; first_tile < token_tiles; first_tile += max_tiles_per_dispatch) {
                const std::array<std::uint32_t, 8> projection_parameters{
                    static_cast<std::uint32_t>(query_width), static_cast<std::uint32_t>(rows), output_tensor.type,
                    0, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(token_count),
                    static_cast<std::uint32_t>(first_tile), static_cast<std::uint32_t>(query_width) | 0x80000000u};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(projection_parameters), projection_parameters.data());
                const auto tile_count = std::min(max_tiles_per_dispatch, token_tiles - first_tile);
                const auto row_tiles = (rows + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE;
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(row_tiles),
                              static_cast<std::uint32_t>(tile_count), 1);
            }
            VkBuffer result_buffer = output.handle;
            if (ffn) {
                VkMemoryBarrier output_projection_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                output_projection_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_projection_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &output_projection_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_prefill_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[4], 0, nullptr);
                const auto residual_offset = static_cast<std::uint32_t>(input_bytes / sizeof(float));
                const auto norm_offset = residual_offset + static_cast<std::uint32_t>(output_values);
                const std::array<std::uint32_t, 8> norm_parameters{
                    static_cast<std::uint32_t>(rows), residual_offset, norm_offset,
                    std::bit_cast<std::uint32_t>(ffn->rms_norm_epsilon), 5,
                    static_cast<std::uint32_t>(token_count), 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(norm_parameters), norm_parameters.data());
                vkCmdDispatch(command_buffer, 1, static_cast<std::uint32_t>(token_count), 1);

                VkMemoryBarrier norm_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                norm_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                norm_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &norm_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, prefill_pipeline);
                for (std::size_t projection = 0; projection < 2; ++projection) {
                    const auto& tensor = *ffn->projections[projection].tensor;
                    // The activation descriptor already starts at the normalized
                    // half of qkv_workspace, so its logical token stride is one
                    // hidden row rather than the full residual+normalized pair.
                    const auto input_stride = rows;
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(ffn_rows[projection]),
                        tensor.type, static_cast<std::uint32_t>(projection * intermediate_width),
                        static_cast<std::uint32_t>(2 * intermediate_width), static_cast<std::uint32_t>(token_count),
                        0, static_cast<std::uint32_t>(input_stride) | 0x80000000u};
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &descriptor_sets[1 + projection], 0, nullptr);
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer,
                                  static_cast<std::uint32_t>((ffn_rows[projection] + YNIX_OUTPUT_ROW_TILE - 1) /
                                                             YNIX_OUTPUT_ROW_TILE),
                                  static_cast<std::uint32_t>(token_tiles), 1);
                }

                VkMemoryBarrier ffn_projection_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                ffn_projection_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                ffn_projection_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &ffn_projection_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, silu_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[8], 0, nullptr);
                const std::array<std::uint32_t, 4> silu_parameters{
                    static_cast<std::uint32_t>(intermediate_width), static_cast<std::uint32_t>(token_count), 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(silu_parameters), silu_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((intermediate_width + 127) / 128),
                              static_cast<std::uint32_t>(token_count), 1);

                VkMemoryBarrier activation_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                activation_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                activation_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &activation_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, prefill_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[3], 0, nullptr);
                const auto& down_tensor = *ffn->projections[2].tensor;
                const std::array<std::uint32_t, 8> down_parameters{
                    static_cast<std::uint32_t>(intermediate_width), static_cast<std::uint32_t>(rows),
                    down_tensor.type, 0, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(token_count),
                    0, static_cast<std::uint32_t>(2 * intermediate_width) | 0x80000000u};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(down_parameters), down_parameters.data());
                vkCmdDispatch(command_buffer,
                              static_cast<std::uint32_t>((rows + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE),
                              static_cast<std::uint32_t>(token_tiles), 1);

                VkMemoryBarrier down_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                down_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                down_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &down_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_prefill_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[5], 0, nullptr);
                const std::array<std::uint32_t, 8> add_parameters{
                    static_cast<std::uint32_t>(rows), 0, 0, 0, 6,
                    static_cast<std::uint32_t>(token_count), 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(add_parameters), add_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((output_values + 127) / 128), 1, 1);
                result_buffer = pair_output.handle;
            }
            VkBufferMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            output_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.buffer = result_buffer;
            output_barrier.offset = 0;
            output_barrier.size = output_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &output_barrier, 0, nullptr);
            submit_commands();
            cache.length = position + token_count;
            std::vector<float> result(output_values);
            const auto* result_mapped = static_cast<const float*>(ffn ? pair_output.mapped : output.mapped);
            std::memcpy(result.data(), result_mapped, output_bytes);
            return result;
        } catch (...) {
            flush_pending_uploads_noexcept();
            if (layer < device_kv_caches.size()) {
                auto& cache = device_kv_caches[layer];
                cache.disabled = true;
                cache.capacity = 0;
                cache.length = 0;
                destroy_buffer(cache.keys);
                destroy_buffer(cache.values);
            }
            return std::nullopt;
        }
    }

    std::optional<VulkanQkvAttentionResult> qkv_attention_output(
        std::size_t layer, std::size_t position, std::size_t max_context, std::size_t token_count,
        std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
        float rms_norm_epsilon, float rope_frequency_base,
        std::span<const VulkanMatVecRequest> qkv_projections,
        std::span<const float> normalized_input,
        std::span<const float> q_norm, std::span<const float> k_norm,
        std::span<const float> q_bias, std::span<const float> k_bias, std::span<const float> v_bias,
        const TensorInfo& output_tensor, std::span<const std::byte> output_weights,
        const VulkanFfnRequest* ffn) {
        if (qkv_projections.size() != 3 || query_heads == 0 || kv_heads == 0 ||
            query_heads % kv_heads != 0 || head_dimension == 0 || head_dimension > 128 ||
            head_dimension % 2 != 0 || max_context == 0 || max_context > 4096 || token_count == 0 ||
            token_count > max_vulkan_prefill_token_batch || position > max_context ||
            token_count > max_context - position ||
            query_heads > UINT32_MAX || kv_heads > UINT32_MAX ||
            head_dimension > UINT32_MAX || position > UINT32_MAX || normalized_input.empty() ||
            !(rms_norm_epsilon > 0.0f) || !(rope_frequency_base > 0.0f)) return std::nullopt;

        if ((!q_norm.empty() && q_norm.size() != head_dimension) ||
            (!k_norm.empty() && k_norm.size() != head_dimension)) return std::nullopt;
        const auto q_width = query_heads * head_dimension;
        const auto kv_width = kv_heads * head_dimension;
        if ((!q_bias.empty() && q_bias.size() != q_width) ||
            (!k_bias.empty() && k_bias.size() != kv_width) ||
            (!v_bias.empty() && v_bias.size() != kv_width) ||
            q_width > std::numeric_limits<std::size_t>::max() - 2 * kv_width) return std::nullopt;
        const auto packed_width = q_width + 2 * kv_width;
        if (packed_width > properties.limits.maxStorageBufferRange / sizeof(float) ||
            normalized_input.size() > std::numeric_limits<std::uint32_t>::max()) return std::nullopt;

        const auto supported_type = [](std::uint32_t type) {
            return type == 0 || type == 1 || type == 8 || type == 12 || type == 13 || type == 14 || type == 30;
        };
        struct ProjectionWork {
            const TensorInfo* tensor{};
            std::size_t rows{};
            std::size_t row_bytes{};
            std::size_t output_base{};
        };
        std::array<ProjectionWork, 3> work{};
        std::array<WeightUploadRequest, 7> upload_requests{};
        if (!qkv_projections[0].tensor || qkv_projections[0].tensor->dimensions.size() < 2) return std::nullopt;
        const auto input_width = static_cast<std::size_t>(qkv_projections[0].tensor->dimensions[0]);
        if (input_width == 0 || input_width > std::numeric_limits<std::size_t>::max() / token_count ||
            normalized_input.size() != input_width * token_count) return std::nullopt;
        const auto max_range = static_cast<std::size_t>(properties.limits.maxStorageBufferRange);
        std::size_t output_base = 0;
        try {
            for (std::size_t index = 0; index < 3; ++index) {
                if (!qkv_projections[index].tensor || !supported_type(qkv_projections[index].tensor->type))
                    return std::nullopt;
                const auto& tensor = *qkv_projections[index].tensor;
                if (tensor.dimensions.size() < 2 || tensor.dimensions[0] != input_width) return std::nullopt;
                std::uint64_t rows64 = 1;
                for (std::size_t dimension = 1; dimension < tensor.dimensions.size(); ++dimension) {
                    if (tensor.dimensions[dimension] == 0 || rows64 > UINT64_MAX / tensor.dimensions[dimension])
                        return std::nullopt;
                    rows64 *= tensor.dimensions[dimension];
                }
                const auto expected_rows = index == 0 ? q_width : kv_width;
                if (rows64 != expected_rows) return std::nullopt;
                const auto block_width = tensor.type == 8 ? std::size_t{32} :
                    (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) ? std::size_t{1} : std::size_t{256};
                if (input_width % block_width != 0) return std::nullopt;
                const auto row_bytes = tensor.type == 0 ? input_width * 4 :
                    (tensor.type == 1 || tensor.type == 30) ? input_width * 2 :
                    input_width / block_width * (tensor.type == 8 ? 34 : tensor.type == 12 ? 144 :
                                                 tensor.type == 13 ? 176 : 210);
                if (row_bytes == 0 || rows64 > qkv_projections[index].weights.size() / row_bytes ||
                    rows64 > UINT32_MAX || rows64 > properties.limits.maxComputeWorkGroupCount[0] ||
                    rows64 > std::numeric_limits<std::size_t>::max() - output_base) return std::nullopt;
                work[index] = {&tensor, static_cast<std::size_t>(rows64), row_bytes, output_base};
                upload_requests[index] = {qkv_projections[index].weights.data(),
                    qkv_projections[index].weights.first(static_cast<std::size_t>(rows64) * row_bytes)};
                output_base += static_cast<std::size_t>(rows64);
            }
            if (output_base != packed_width || !supported_type(output_tensor.type) ||
                output_tensor.dimensions.size() < 2 || output_tensor.dimensions[0] != q_width)
                return std::nullopt;
            std::uint64_t output_rows64 = 1;
            for (std::size_t i = 1; i < output_tensor.dimensions.size(); ++i) {
                if (output_tensor.dimensions[i] == 0 || output_rows64 > UINT64_MAX / output_tensor.dimensions[i])
                    return std::nullopt;
                output_rows64 *= output_tensor.dimensions[i];
            }
            const auto output_rows = static_cast<std::size_t>(output_rows64);
            const auto output_block = output_tensor.type == 8 ? std::size_t{32} :
                (output_tensor.type == 0 || output_tensor.type == 1 || output_tensor.type == 30)
                    ? std::size_t{1} : std::size_t{256};
            if (output_rows == 0 || output_rows > UINT32_MAX ||
                output_rows > properties.limits.maxComputeWorkGroupCount[0] || q_width % output_block != 0)
                return std::nullopt;
            const auto output_row_bytes = output_tensor.type == 0 ? q_width * 4 :
                (output_tensor.type == 1 || output_tensor.type == 30) ? q_width * 2 :
                q_width / output_block * (output_tensor.type == 8 ? 34 : output_tensor.type == 12 ? 144 :
                                           output_tensor.type == 13 ? 176 : 210);
            if (output_row_bytes == 0 || output_rows > output_weights.size() / output_row_bytes ||
                output_rows > max_range / sizeof(float) / token_count ||
                output_rows > (std::numeric_limits<std::size_t>::max() / sizeof(float) - 2 * kv_width) / token_count)
                return std::nullopt;
            upload_requests[3] = {output_weights.data(), output_weights.first(output_rows * output_row_bytes)};

            std::size_t intermediate_width = 0;
            std::array<std::size_t, 3> ffn_rows{};
            std::array<std::size_t, 3> ffn_row_bytes{};
            if (ffn) {
                if (output_rows > std::numeric_limits<std::size_t>::max() / token_count ||
                    ffn->residual.size() != output_rows * token_count || ffn->norm_weights.size() != output_rows ||
                    output_rows > UINT32_MAX) return std::nullopt;
                for (std::size_t index = 0; index < 3; ++index) {
                    const auto& request = ffn->projections[index];
                    if (!request.tensor || !supported_type(request.tensor->type) ||
                        request.tensor->dimensions.size() < 2) return std::nullopt;
                    const auto& tensor = *request.tensor;
                    std::uint64_t rows64 = 1;
                    for (std::size_t dim = 1; dim < tensor.dimensions.size(); ++dim) {
                        if (tensor.dimensions[dim] == 0 || rows64 > UINT64_MAX / tensor.dimensions[dim])
                            return std::nullopt;
                        rows64 *= tensor.dimensions[dim];
                    }
                    if (index < 2) {
                        if (tensor.dimensions[0] != output_rows) return std::nullopt;
                        if (intermediate_width == 0) intermediate_width = static_cast<std::size_t>(rows64);
                        else if (intermediate_width != rows64) return std::nullopt;
                    } else if (tensor.dimensions[0] != intermediate_width || rows64 != output_rows) {
                        return std::nullopt;
                    }
                    const auto input_width_ffn = index < 2 ? output_rows : intermediate_width;
                    const auto block_width = tensor.type == 8 ? std::size_t{32} :
                        (tensor.type == 0 || tensor.type == 1 || tensor.type == 30) ? std::size_t{1} : std::size_t{256};
                    if (input_width_ffn == 0 || input_width_ffn % block_width != 0 || rows64 > UINT32_MAX ||
                        rows64 > properties.limits.maxComputeWorkGroupCount[0]) return std::nullopt;
                    const auto row_bytes = tensor.type == 0 ? input_width_ffn * 4 :
                        (tensor.type == 1 || tensor.type == 30) ? input_width_ffn * 2 :
                        input_width_ffn / block_width * (tensor.type == 8 ? 34 : tensor.type == 12 ? 144 :
                                                         tensor.type == 13 ? 176 : 210);
                    if (row_bytes == 0 || rows64 > request.weights.size() / row_bytes) return std::nullopt;
                    ffn_rows[index] = static_cast<std::size_t>(rows64);
                    ffn_row_bytes[index] = row_bytes;
                    upload_requests[4 + index] = {request.weights.data(), request.weights.first(ffn_rows[index] * row_bytes)};
                }
                if (intermediate_width > UINT32_MAX || intermediate_width > max_range / token_count / (2 * sizeof(float)) ||
                    output_rows > max_range / token_count / (2 * sizeof(float))) return std::nullopt;
            }

            const auto rope_values_offset = 2 * head_dimension + q_width + 2 * kv_width;
            if (head_dimension > (std::numeric_limits<std::size_t>::max() - rope_values_offset) / token_count)
                return std::nullopt;
            std::vector<float> auxiliary(rope_values_offset + head_dimension * token_count, 0.0f);
            auto copy_aux = [&](std::span<const float> source, std::size_t offset) {
                if (!source.empty()) std::copy(source.begin(), source.end(), auxiliary.begin() +
                                                static_cast<std::ptrdiff_t>(offset));
            };
            copy_aux(q_norm, 0);
            copy_aux(k_norm, head_dimension);
            const auto q_bias_offset = 2 * head_dimension;
            const auto k_bias_offset = q_bias_offset + q_width;
            const auto v_bias_offset = k_bias_offset + kv_width;
            copy_aux(q_bias, q_bias_offset);
            copy_aux(k_bias, k_bias_offset);
            copy_aux(v_bias, v_bias_offset);
            const auto half_dimension = head_dimension / 2;
            for (std::size_t token = 0; token < token_count; ++token) {
                const auto token_rope_offset = rope_values_offset + token * head_dimension;
                for (std::size_t i = 0; i < half_dimension; ++i) {
                    const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dimension);
                    const float angle = static_cast<float>(position + token) / std::pow(rope_frequency_base, exponent);
                    auxiliary[token_rope_offset + i] = std::cos(angle);
                    auxiliary[token_rope_offset + half_dimension + i] = std::sin(angle);
                }
            }
            const auto normalized_value_count = input_width * token_count;
            if (auxiliary.size() > std::numeric_limits<std::size_t>::max() - normalized_value_count)
                return std::nullopt;
            std::vector<float> host_input;
            const auto residual_offset = normalized_value_count + auxiliary.size();
            const auto ffn_values = ffn ? output_rows * token_count : 0;
            const auto norm_offset = residual_offset + ffn_values;
            host_input.reserve(norm_offset + (ffn ? output_rows : 0));
            host_input.insert(host_input.end(), normalized_input.begin(), normalized_input.end());
            host_input.insert(host_input.end(), auxiliary.begin(), auxiliary.end());
            if (ffn) {
                host_input.insert(host_input.end(), ffn->residual.begin(), ffn->residual.end());
                host_input.insert(host_input.end(), ffn->norm_weights.begin(), ffn->norm_weights.end());
            }
            const auto host_input_bytes = host_input.size() * sizeof(float);
            const auto normalized_bytes = normalized_value_count * sizeof(float);
            const auto qkv_bytes = packed_width * token_count * sizeof(float);
            const auto q_bytes = q_width * token_count * sizeof(float);
            const auto kv_bytes = kv_width * token_count * sizeof(float);
            const auto kv_cache_bytes = max_context * kv_width * sizeof(float);
            if (host_input_bytes > max_range || qkv_bytes > max_range || kv_cache_bytes > max_range ||
                q_bytes > max_range || output_rows * token_count * sizeof(float) + 2 * kv_bytes > max_range)
                return std::nullopt;

            if (device_kv_caches.size() <= layer) device_kv_caches.resize(layer + 1);
            auto& cache = device_kv_caches[layer];
            if (cache.disabled || cache.length != position || (cache.capacity < max_context && position != 0))
                return std::nullopt;

            std::size_t required_weight_bytes = 0;
            const auto active_upload_count = ffn ? upload_requests.size() : std::size_t{4};
            for (std::size_t upload_index = 0; upload_index < active_upload_count; ++upload_index) {
                const auto& request = upload_requests[upload_index];
                if (weight_buffers.contains(request.key)) continue;
                if (rejected_weights.contains(request.key) ||
                    request.bytes.size() > effective_weight_budget -
                        std::min(effective_weight_budget, resident_weight_bytes + required_weight_bytes)) {
                    return std::nullopt;
                }
                if (request.bytes.size() > std::numeric_limits<std::size_t>::max() - required_weight_bytes)
                    return std::nullopt;
                required_weight_bytes += request.bytes.size();
            }

            if (cache.capacity < max_context) {
                destroy_buffer(cache.keys);
                destroy_buffer(cache.values);
                cache.capacity = 0;
                if (memory_budget_supported) refresh_memory_budget();
                const auto available = memory_budget_supported ? available_local_memory :
                    (local_memory > current_device_local_bytes ? local_memory - current_device_local_bytes : 0);
                const auto safe_available = available - available / 4;
                if (kv_cache_bytes > safe_available / 2) { cache.disabled = true; return std::nullopt; }
                cache.keys = create_buffer(kv_cache_bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                cache.values = create_buffer(kv_cache_bytes,
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                cache.capacity = max_context;
            }

            const auto output_count = output_rows * token_count;
            const auto result_values = output_count + 2 * kv_width * token_count;
            const auto result_bytes = result_values * sizeof(float);
            const bool batched = token_count > 1;
            ensure_host_buffer(input, host_input_bytes);
            ensure_host_buffer(output, result_bytes);
            if (batched)
                ensure_device_buffer(qkv_input_device, host_input_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
            Buffer& shader_input = batched ? qkv_input_device : input;
            const auto qkv_workspace_bytes = ffn ? std::max(qkv_bytes, 2 * output_count * sizeof(float)) : qkv_bytes;
            const auto temporary_bytes = ffn ? std::max(qkv_bytes, 2 * intermediate_width * token_count * sizeof(float)) : qkv_bytes;
            ensure_device_buffer(qkv_workspace, qkv_workspace_bytes);
            ensure_device_buffer(temporary, temporary_bytes);
            std::memcpy(input.mapped, host_input.data(), host_input_bytes);
            auto weight_buffers_for_work = ensure_weights_batch(
                std::span<const WeightUploadRequest>(upload_requests.data(), active_upload_count));

            for (std::size_t index = 0; index < 3; ++index) {
                const auto& item = work[index];
                const VkDescriptorBufferInfo descriptors[3]{
                    {weight_buffers_for_work[index]->handle, 0, item.rows * item.row_bytes},
                    {shader_input.handle, 0, normalized_bytes},
                    {qkv_workspace.handle, 0, qkv_bytes}};
                VkWriteDescriptorSet writes[3]{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[binding].dstSet = descriptor_sets[index];
                    writes[binding].dstBinding = binding;
                    writes[binding].descriptorCount = 1;
                    writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[binding].pBufferInfo = &descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
            }
            const VkDescriptorBufferInfo transform_descriptors[3]{
                {qkv_workspace.handle, 0, qkv_bytes},
                {shader_input.handle, 0, host_input_bytes},
                {temporary.handle, 0, qkv_bytes}};
            VkWriteDescriptorSet transform_writes[3]{};
            for (std::uint32_t binding = 0; binding < 3; ++binding) {
                transform_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                transform_writes[binding].dstSet = descriptor_sets[3];
                transform_writes[binding].dstBinding = binding;
                transform_writes[binding].descriptorCount = 1;
                transform_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                transform_writes[binding].pBufferInfo = &transform_descriptors[binding];
            }
            vkUpdateDescriptorSets(device, 3, transform_writes, 0, nullptr);
            const VkDescriptorBufferInfo attention_descriptors[4]{
                {temporary.handle, 0, q_bytes},
                {cache.keys.handle, 0, (position + token_count) * kv_width * sizeof(float)},
                {cache.values.handle, 0, (position + token_count) * kv_width * sizeof(float)},
                {qkv_workspace.handle, 0, q_bytes}};
            VkWriteDescriptorSet attention_writes[4]{};
            for (std::uint32_t binding = 0; binding < 4; ++binding) {
                attention_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                attention_writes[binding].dstSet = attention_descriptor_set;
                attention_writes[binding].dstBinding = binding;
                attention_writes[binding].descriptorCount = 1;
                attention_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                attention_writes[binding].pBufferInfo = &attention_descriptors[binding];
            }
            vkUpdateDescriptorSets(device, 4, attention_writes, 0, nullptr);
            const VkDescriptorBufferInfo output_descriptors[3]{
                {weight_buffers_for_work[3]->handle, 0, output_rows * output_row_bytes},
                {qkv_workspace.handle, 0, q_bytes},
                {ffn ? temporary.handle : output.handle, 0, output_count * sizeof(float)}};
            VkWriteDescriptorSet output_writes[3]{};
            for (std::uint32_t binding = 0; binding < 3; ++binding) {
                output_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                output_writes[binding].dstSet = descriptor_sets[4];
                output_writes[binding].dstBinding = binding;
                output_writes[binding].descriptorCount = 1;
                output_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                output_writes[binding].pBufferInfo = &output_descriptors[binding];
            }
            vkUpdateDescriptorSets(device, 3, output_writes, 0, nullptr);

            if (ffn) {
                const auto set_projection = [&](VkDescriptorSet set, Buffer& weights, std::size_t rows,
                                                std::size_t row_bytes, Buffer& input_buffer, VkDeviceSize input_offset,
                                                VkDeviceSize input_range, Buffer& output_buffer,
                                                VkDeviceSize output_range) {
                    const VkDescriptorBufferInfo descriptors[3]{
                        {weights.handle, 0, rows * row_bytes},
                        {input_buffer.handle, input_offset, input_range},
                        {output_buffer.handle, 0, output_range}};
                    VkWriteDescriptorSet writes[3]{};
                    for (std::uint32_t binding = 0; binding < 3; ++binding) {
                        writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        writes[binding].dstSet = set;
                        writes[binding].dstBinding = binding;
                        writes[binding].descriptorCount = 1;
                        writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        writes[binding].pBufferInfo = &descriptors[binding];
                    }
                    vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
                };
                const auto hidden_bytes = output_count * sizeof(float);
                const auto intermediate_workspace_bytes = 2 * intermediate_width * token_count * sizeof(float);
                set_projection(descriptor_sets[6], *weight_buffers_for_work[4], ffn_rows[0], ffn_row_bytes[0],
                               qkv_workspace, hidden_bytes, hidden_bytes, temporary, intermediate_workspace_bytes);
                set_projection(descriptor_sets[7], *weight_buffers_for_work[5], ffn_rows[1], ffn_row_bytes[1],
                               qkv_workspace, hidden_bytes, hidden_bytes, temporary, intermediate_workspace_bytes);
                set_projection(descriptor_sets[9], *weight_buffers_for_work[6], ffn_rows[2], ffn_row_bytes[2],
                               temporary, 0, intermediate_workspace_bytes, output, hidden_bytes);

                const VkDescriptorBufferInfo residual_descriptors[4]{
                    {temporary.handle, 0, hidden_bytes},
                    {shader_input.handle, 0, host_input_bytes},
                    {qkv_workspace.handle, 0, 2 * hidden_bytes},
                    {shader_input.handle, 0, host_input_bytes}};
                VkWriteDescriptorSet residual_writes[4]{};
                for (std::uint32_t binding = 0; binding < 4; ++binding) {
                    residual_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    residual_writes[binding].dstSet = descriptor_sets[5];
                    residual_writes[binding].dstBinding = binding;
                    residual_writes[binding].descriptorCount = 1;
                    residual_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    residual_writes[binding].pBufferInfo = &residual_descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 4, residual_writes, 0, nullptr);
                const VkDescriptorBufferInfo activation_descriptors[3]{
                    {temporary.handle, 0, intermediate_workspace_bytes},
                    {shader_input.handle, 0, normalized_bytes}, {output.handle, 0, result_bytes}};
                VkWriteDescriptorSet activation_writes[3]{};
                for (std::uint32_t binding = 0; binding < 3; ++binding) {
                    activation_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    activation_writes[binding].dstSet = descriptor_sets[8];
                    activation_writes[binding].dstBinding = binding;
                    activation_writes[binding].descriptorCount = 1;
                    activation_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    activation_writes[binding].pBufferInfo = &activation_descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 3, activation_writes, 0, nullptr);
                const VkDescriptorBufferInfo add_descriptors[4]{
                    {output.handle, 0, hidden_bytes},
                    {qkv_workspace.handle, 0, hidden_bytes},
                    {output.handle, 0, hidden_bytes},
                    {qkv_workspace.handle, 0, 2 * hidden_bytes}};
                VkWriteDescriptorSet add_writes[4]{};
                for (std::uint32_t binding = 0; binding < 4; ++binding) {
                    add_writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    add_writes[binding].dstSet = descriptor_sets[10];
                    add_writes[binding].dstBinding = binding;
                    add_writes[binding].descriptorCount = 1;
                    add_writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    add_writes[binding].pBufferInfo = &add_descriptors[binding];
                }
                vkUpdateDescriptorSets(device, 4, add_writes, 0, nullptr);
            }

            begin_commands();
            record_weight_upload_barrier();
            VkBufferMemoryBarrier host_input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            host_input_barrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
            host_input_barrier.dstAccessMask = batched ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_SHADER_READ_BIT;
            host_input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            host_input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            host_input_barrier.buffer = input.handle;
            host_input_barrier.offset = 0;
            host_input_barrier.size = host_input_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT,
                                 batched ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 1, &host_input_barrier, 0, nullptr);
            if (batched) {
                const VkBufferCopy input_copy{0, 0, host_input_bytes};
                vkCmdCopyBuffer(command_buffer, input.handle, qkv_input_device.handle, 1, &input_copy);
                VkBufferMemoryBarrier copied_input_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                copied_input_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                copied_input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                copied_input_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                copied_input_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                copied_input_barrier.buffer = qkv_input_device.handle;
                copied_input_barrier.offset = 0;
                copied_input_barrier.size = host_input_bytes;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr,
                                     1, &copied_input_barrier, 0, nullptr);
            }
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                              batched ? prefill_pipeline : pipeline);
            const auto token_tiles = (token_count + YNIX_PREFILL_TOKEN_TILE_WIDTH - 1) / YNIX_PREFILL_TOKEN_TILE_WIDTH;
            for (std::size_t index = 0; index < 3; ++index) {
                const auto& item = work[index];
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[index], 0, nullptr);
                const std::array<std::uint32_t, 8> parameters{
                    static_cast<std::uint32_t>(input_width), static_cast<std::uint32_t>(item.rows),
                    item.tensor->type, static_cast<std::uint32_t>(item.output_base),
                    static_cast<std::uint32_t>(packed_width), static_cast<std::uint32_t>(token_count), 0,
                    static_cast<std::uint32_t>(input_width) | (batched ? 0x80000000u : 0u)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(parameters), parameters.data());
                vkCmdDispatch(command_buffer,
                              static_cast<std::uint32_t>(batched
                                  ? (item.rows + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE
                                  : item.rows),
                              static_cast<std::uint32_t>(batched ? token_tiles : 1), 1);
            }

            VkMemoryBarrier qkv_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            qkv_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            qkv_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &qkv_barrier, 0, nullptr, 0, nullptr);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                              batched ? qkv_transform_prefill_pipeline : qkv_transform_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &descriptor_sets[3], 0, nullptr);
            if (batched) {
                const std::array<std::uint32_t, 10> transform_parameters{
                    static_cast<std::uint32_t>(query_heads), static_cast<std::uint32_t>(kv_heads),
                    static_cast<std::uint32_t>(head_dimension), static_cast<std::uint32_t>(position),
                    static_cast<std::uint32_t>(!q_norm.empty()), std::bit_cast<std::uint32_t>(rms_norm_epsilon),
                    std::bit_cast<std::uint32_t>(rope_frequency_base), static_cast<std::uint32_t>(input_width),
                    static_cast<std::uint32_t>(token_count), static_cast<std::uint32_t>(normalized_value_count)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(transform_parameters), transform_parameters.data());
            } else {
                const std::array<std::uint32_t, 8> transform_parameters{
                    static_cast<std::uint32_t>(query_heads), static_cast<std::uint32_t>(kv_heads),
                    static_cast<std::uint32_t>(head_dimension), static_cast<std::uint32_t>(position),
                    static_cast<std::uint32_t>(!q_norm.empty()), std::bit_cast<std::uint32_t>(rms_norm_epsilon),
                    std::bit_cast<std::uint32_t>(rope_frequency_base), static_cast<std::uint32_t>(input_width)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(transform_parameters), transform_parameters.data());
            }
            vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(std::max(query_heads, kv_heads)),
                          static_cast<std::uint32_t>(token_count), 3);

            VkMemoryBarrier transform_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            transform_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            transform_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &transform_barrier, 0, nullptr, 0, nullptr);
            std::vector<VkBufferCopy> key_copies(token_count), value_copies(token_count);
            std::vector<VkBufferCopy> save_key_copies(token_count), save_value_copies(token_count);
            const auto kv_width_bytes = kv_width * sizeof(float);
            for (std::size_t token = 0; token < token_count; ++token) {
                key_copies[token] = {q_bytes + token * kv_width_bytes,
                                     (position + token) * kv_width_bytes, kv_width_bytes};
                value_copies[token] = {q_bytes + kv_bytes + token * kv_width_bytes,
                                       (position + token) * kv_width_bytes, kv_width_bytes};
                save_key_copies[token] = {key_copies[token].srcOffset,
                    output_count * sizeof(float) + token * kv_width_bytes, kv_width_bytes};
                save_value_copies[token] = {value_copies[token].srcOffset,
                    (output_count + kv_width * token_count) * sizeof(float) + token * kv_width_bytes, kv_width_bytes};
            }
            vkCmdCopyBuffer(command_buffer, temporary.handle, cache.keys.handle,
                            static_cast<std::uint32_t>(token_count), key_copies.data());
            vkCmdCopyBuffer(command_buffer, temporary.handle, cache.values.handle,
                            static_cast<std::uint32_t>(token_count), value_copies.data());
            vkCmdCopyBuffer(command_buffer, temporary.handle, output.handle,
                            static_cast<std::uint32_t>(token_count), save_key_copies.data());
            vkCmdCopyBuffer(command_buffer, temporary.handle, output.handle,
                            static_cast<std::uint32_t>(token_count), save_value_copies.data());
            VkMemoryBarrier cache_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            cache_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            cache_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cache_barrier, 0, nullptr, 0, nullptr);

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, attention_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, attention_pipeline_layout,
                                    0, 1, &attention_descriptor_set, 0, nullptr);
            const std::array<std::uint32_t, 5> attention_parameters{
                static_cast<std::uint32_t>(query_heads), static_cast<std::uint32_t>(kv_heads),
                static_cast<std::uint32_t>(head_dimension), static_cast<std::uint32_t>(position),
                static_cast<std::uint32_t>(token_count)};
            vkCmdPushConstants(command_buffer, attention_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(attention_parameters), attention_parameters.data());
            vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(query_heads),
                          static_cast<std::uint32_t>(token_count), 1);

            VkMemoryBarrier attention_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            attention_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            attention_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                 1, &attention_barrier, 0, nullptr, 0, nullptr);
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                              batched ? prefill_pipeline : pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &descriptor_sets[4], 0, nullptr);
            const std::array<std::uint32_t, 8> output_parameters{
                static_cast<std::uint32_t>(q_width), static_cast<std::uint32_t>(output_rows),
                output_tensor.type, 0, static_cast<std::uint32_t>(output_rows), static_cast<std::uint32_t>(token_count), 0,
                static_cast<std::uint32_t>(q_width) | (batched ? 0x80000000u : 0u)};
            vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(output_parameters), output_parameters.data());
            vkCmdDispatch(command_buffer,
                          static_cast<std::uint32_t>(batched
                              ? (output_rows + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE
                              : output_rows),
                          static_cast<std::uint32_t>(batched ? token_tiles : 1), 1);

            if (ffn) {
                VkMemoryBarrier attention_output_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                attention_output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                attention_output_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &attention_output_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  batched ? residual_rms_prefill_pipeline : residual_rms_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[5], 0, nullptr);
                const std::array<std::uint32_t, 8> rms_parameters{
                    static_cast<std::uint32_t>(output_rows), static_cast<std::uint32_t>(residual_offset),
                    static_cast<std::uint32_t>(norm_offset), std::bit_cast<std::uint32_t>(rms_norm_epsilon),
                    batched ? 5u : 0u, static_cast<std::uint32_t>(token_count), 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(rms_parameters), rms_parameters.data());
                vkCmdDispatch(command_buffer, 1, static_cast<std::uint32_t>(batched ? token_count : 1), 1);

                VkMemoryBarrier norm_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                norm_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                norm_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &norm_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  batched ? prefill_pipeline : pipeline);
                for (std::size_t projection = 0; projection < 2; ++projection) {
                    const auto& tensor = *ffn->projections[projection].tensor;
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &descriptor_sets[6 + projection], 0, nullptr);
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(output_rows), static_cast<std::uint32_t>(ffn_rows[projection]),
                        tensor.type, static_cast<std::uint32_t>(projection * intermediate_width),
                        static_cast<std::uint32_t>(2 * intermediate_width), static_cast<std::uint32_t>(token_count), 0,
                        static_cast<std::uint32_t>(output_rows) | (batched ? 0x80000000u : 0u)};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer,
                                  static_cast<std::uint32_t>(batched
                                      ? (ffn_rows[projection] + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE
                                      : ffn_rows[projection]),
                                  static_cast<std::uint32_t>(batched ? token_tiles : 1), 1);
                }

                VkMemoryBarrier activation_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                activation_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                activation_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                     1, &activation_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, silu_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[8], 0, nullptr);
                const std::array<std::uint32_t, 4> silu_parameters{
                    static_cast<std::uint32_t>(intermediate_width), static_cast<std::uint32_t>(token_count), 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(silu_parameters), silu_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((intermediate_width + 127) / 128),
                              static_cast<std::uint32_t>(token_count), 1);

                VkMemoryBarrier down_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                down_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                down_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &down_barrier, 0, nullptr, 0, nullptr);
                const auto& down_tensor = *ffn->projections[2].tensor;
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  batched ? prefill_pipeline : pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[9], 0, nullptr);
                const std::array<std::uint32_t, 8> down_parameters{
                    static_cast<std::uint32_t>(intermediate_width), static_cast<std::uint32_t>(output_rows),
                    down_tensor.type, 0, static_cast<std::uint32_t>(output_rows), static_cast<std::uint32_t>(token_count), 0,
                    static_cast<std::uint32_t>(2 * intermediate_width) | (batched ? 0x80000000u : 0u)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(down_parameters), down_parameters.data());
                vkCmdDispatch(command_buffer,
                              static_cast<std::uint32_t>(batched
                                  ? (output_rows + YNIX_OUTPUT_ROW_TILE - 1) / YNIX_OUTPUT_ROW_TILE
                                  : output_rows),
                              static_cast<std::uint32_t>(batched ? token_tiles : 1), 1);

                VkMemoryBarrier add_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                add_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                add_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &add_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  batched ? residual_rms_prefill_pipeline : residual_rms_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[10], 0, nullptr);
                const std::array<std::uint32_t, 8> add_parameters{
                    static_cast<std::uint32_t>(output_rows), 0, 0, 0, batched ? 6u : 1u,
                    static_cast<std::uint32_t>(token_count), 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(add_parameters), add_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((output_count + 127) / 128), 1, 1);
            }

            VkBufferMemoryBarrier result_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            result_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            result_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            result_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            result_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            result_barrier.buffer = output.handle;
            result_barrier.offset = 0;
            result_barrier.size = result_bytes;
            vkCmdPipelineBarrier(command_buffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &result_barrier, 0, nullptr);
            submit_commands();
            cache.length = position + token_count;

            const auto* host_values = static_cast<const float*>(output.mapped);
            VulkanQkvAttentionResult result;
            result.output.assign(host_values, host_values + output_count);
            result.key.assign(host_values + output_count, host_values + output_count + kv_width * token_count);
            result.value.assign(host_values + output_count + kv_width * token_count,
                                host_values + result_values);
            return result;
        } catch (...) {
            flush_pending_uploads_noexcept();
            if (layer < device_kv_caches.size()) {
                auto& cache = device_kv_caches[layer];
                cache.disabled = true;
                cache.capacity = 0;
                cache.length = 0;
                destroy_buffer(cache.keys);
                destroy_buffer(cache.values);
            }
            return std::nullopt;
        }
    }

    std::optional<VulkanDecodeChainResult> qwen_decode_chain(
        std::size_t position, std::size_t max_context,
        std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
        float rms_norm_epsilon, float rope_frequency_base,
        std::span<const float> first_residual,
        std::span<const VulkanDecodeLayerRequest> layers,
        bool calculate_logits, std::span<const float> output_norm,
        const VulkanMatVecRequest* logits_projection, bool capture_layer_outputs) {
        if (layers.size() < 2 || layers.size() > 40 || query_heads == 0 || kv_heads == 0 ||
            query_heads % kv_heads != 0 || head_dimension == 0 || head_dimension > 128 ||
            head_dimension % 2 != 0 || max_context == 0 || max_context > 4096 ||
            position >= max_context || query_heads > UINT32_MAX || kv_heads > UINT32_MAX ||
            head_dimension > UINT32_MAX || position > UINT32_MAX || first_residual.empty() ||
            !(rms_norm_epsilon > 0.0f) || !(rope_frequency_base > 0.0f)) return std::nullopt;

        constexpr std::size_t projection_count = 7;
        const auto hidden_layer_count = layers.size();
        for (std::size_t i = 1; i < layers.size(); ++i)
            if (layers[i].layer != layers[i - 1].layer + 1) return std::nullopt;
        const auto supported_type = [](std::uint32_t type) {
            return type == 0 || type == 1 || type == 8 || type == 12 || type == 13 || type == 14 || type == 30;
        };
        struct ProjectionWork {
            const TensorInfo* tensor{};
            std::size_t rows{};
            std::size_t row_bytes{};
            std::size_t output_base{};
        };
        struct PreparedLayer {
            std::array<ProjectionWork, 3> qkv_work{};
            std::array<std::size_t, 3> ffn_rows{};
            std::array<std::size_t, 3> ffn_row_bytes{};
            std::array<WeightUploadRequest, projection_count> uploads{};
            std::vector<float> host_values;
            std::size_t hidden_width{};
            std::size_t q_width{};
            std::size_t kv_width{};
            std::size_t packed_width{};
            std::size_t intermediate_width{};
            std::size_t qkv_bytes{};
            std::size_t q_bytes{};
            std::size_t kv_bytes{};
            std::size_t auxiliary_offset{};
            std::size_t auxiliary_size{};
            std::size_t residual_offset{};
            std::size_t ffn_norm_offset{};
            std::size_t attention_norm_offset{};
            std::size_t output_norm_offset{};
            std::size_t host_bytes{};
        };
        std::vector<PreparedLayer> prepared(hidden_layer_count);
        std::vector<WeightUploadRequest> all_uploads(
            projection_count * hidden_layer_count + (calculate_logits ? 1 : 0));
        std::size_t logits_rows = 0;
        std::size_t logits_row_bytes = 0;
        std::size_t logits_rows_per_dispatch = 0;
        const auto max_range = static_cast<std::size_t>(properties.limits.maxStorageBufferRange);
        const auto row_bytes_for = [](std::uint32_t type, std::size_t width) -> std::size_t {
            const auto block_width = type == 8 ? std::size_t{32} :
                (type == 0 || type == 1 || type == 30) ? std::size_t{1} : std::size_t{256};
            if (width == 0 || width % block_width != 0) return 0;
            if (type == 0) return width * 4;
            if (type == 1 || type == 30) return width * 2;
            return width / block_width * (type == 8 ? 34 : type == 12 ? 144 : type == 13 ? 176 : 210);
        };
        try {
            const auto hidden_width = first_residual.size();
            const auto q_width = query_heads * head_dimension;
            const auto kv_width = kv_heads * head_dimension;
            if (hidden_width > UINT32_MAX ||
                q_width > std::numeric_limits<std::size_t>::max() - 2 * kv_width) return std::nullopt;
            const auto packed_width = q_width + 2 * kv_width;
            std::size_t max_intermediate_width = 0;
            if (calculate_logits) {
                if (output_norm.size() != hidden_width || !logits_projection || !logits_projection->tensor ||
                    logits_projection->tensor->dimensions.size() < 2 ||
                    logits_projection->tensor->dimensions[0] != hidden_width ||
                    !supported_type(logits_projection->tensor->type)) return std::nullopt;
                std::uint64_t rows64 = 1;
                for (std::size_t dimension = 1; dimension < logits_projection->tensor->dimensions.size(); ++dimension) {
                    if (logits_projection->tensor->dimensions[dimension] == 0 ||
                        rows64 > UINT64_MAX / logits_projection->tensor->dimensions[dimension]) return std::nullopt;
                    rows64 *= logits_projection->tensor->dimensions[dimension];
                }
                logits_row_bytes = row_bytes_for(logits_projection->tensor->type, hidden_width);
                if (rows64 == 0 || rows64 > UINT32_MAX || logits_row_bytes == 0 ||
                    rows64 > logits_projection->weights.size() / logits_row_bytes ||
                    rows64 > max_range / sizeof(float)) return std::nullopt;
                logits_rows = static_cast<std::size_t>(rows64);
                const auto alignment = std::max<VkDeviceSize>(1, properties.limits.minStorageBufferOffsetAlignment);
                const auto period = static_cast<std::size_t>(alignment /
                    std::gcd<VkDeviceSize>(alignment, static_cast<VkDeviceSize>(logits_row_bytes)));
                logits_rows_per_dispatch = std::min<std::size_t>(
                    static_cast<std::size_t>(max_range / logits_row_bytes),
                    properties.limits.maxComputeWorkGroupCount[0]);
                logits_rows_per_dispatch -= logits_rows_per_dispatch % period;
                if (logits_rows_per_dispatch == 0 ||
                    (logits_rows + logits_rows_per_dispatch - 1) / logits_rows_per_dispatch >
                        logits_descriptor_sets.size()) return std::nullopt;
                all_uploads.back() = {logits_projection->weights.data(),
                    logits_projection->weights.first(logits_rows * logits_row_bytes)};
            } else if (!output_norm.empty() || logits_projection != nullptr) {
                return std::nullopt;
            }

            for (std::size_t layer_slot = 0; layer_slot < hidden_layer_count; ++layer_slot) {
                const auto& request = layers[layer_slot];
                auto& item = prepared[layer_slot];
                item.hidden_width = hidden_width;
                item.q_width = q_width;
                item.kv_width = kv_width;
                item.packed_width = packed_width;
                item.qkv_bytes = packed_width * sizeof(float);
                item.q_bytes = q_width * sizeof(float);
                item.kv_bytes = kv_width * sizeof(float);
                if (request.qkv_projections.size() != 3 || request.ffn_norm.size() != hidden_width ||
                    request.ffn_projections[0].tensor == nullptr ||
                    request.ffn_projections[1].tensor == nullptr ||
                    request.ffn_projections[2].tensor == nullptr ||
                    request.output_projection == nullptr ||
                    request.attention_norm.size() != hidden_width ||
                    (!request.q_norm.empty() && request.q_norm.size() != head_dimension) ||
                    (!request.k_norm.empty() && request.k_norm.size() != head_dimension) ||
                    (!request.q_bias.empty() && request.q_bias.size() != q_width) ||
                    (!request.k_bias.empty() && request.k_bias.size() != kv_width) ||
                    (!request.v_bias.empty() && request.v_bias.size() != kv_width)) return std::nullopt;
                if (request.output_projection->dimensions.size() < 2 ||
                    request.output_projection->dimensions[0] != q_width ||
                    !supported_type(request.output_projection->type)) return std::nullopt;

                std::size_t output_base = 0;
                for (std::size_t index = 0; index < 3; ++index) {
                    const auto& projection = request.qkv_projections[index];
                    if (!projection.tensor || !supported_type(projection.tensor->type) ||
                        projection.tensor->dimensions.size() < 2 ||
                        projection.tensor->dimensions[0] != hidden_width) return std::nullopt;
                    std::uint64_t rows64 = 1;
                    for (std::size_t dimension = 1; dimension < projection.tensor->dimensions.size(); ++dimension) {
                        if (projection.tensor->dimensions[dimension] == 0 ||
                            rows64 > UINT64_MAX / projection.tensor->dimensions[dimension]) return std::nullopt;
                        rows64 *= projection.tensor->dimensions[dimension];
                    }
                    const auto expected_rows = index == 0 ? q_width : kv_width;
                    const auto row_bytes = row_bytes_for(projection.tensor->type, hidden_width);
                    if (rows64 != expected_rows || row_bytes == 0 || rows64 > projection.weights.size() / row_bytes ||
                        rows64 > UINT32_MAX || rows64 > properties.limits.maxComputeWorkGroupCount[0])
                        return std::nullopt;
                    item.qkv_work[index] = {projection.tensor, static_cast<std::size_t>(rows64), row_bytes, output_base};
                    item.uploads[index] = {projection.weights.data(),
                        projection.weights.first(static_cast<std::size_t>(rows64) * row_bytes)};
                    output_base += static_cast<std::size_t>(rows64);
                }
                if (output_base != packed_width) return std::nullopt;

                std::uint64_t output_rows64 = 1;
                for (std::size_t dimension = 1; dimension < request.output_projection->dimensions.size(); ++dimension) {
                    if (request.output_projection->dimensions[dimension] == 0 ||
                        output_rows64 > UINT64_MAX / request.output_projection->dimensions[dimension])
                        return std::nullopt;
                    output_rows64 *= request.output_projection->dimensions[dimension];
                }
                if (output_rows64 != hidden_width) return std::nullopt;
                const auto output_row_bytes = row_bytes_for(request.output_projection->type, q_width);
                if (output_row_bytes == 0 || output_rows64 > request.output_weights.size() / output_row_bytes)
                    return std::nullopt;
                item.uploads[3] = {request.output_weights.data(),
                    request.output_weights.first(static_cast<std::size_t>(output_rows64) * output_row_bytes)};

                std::size_t intermediate_width = 0;
                for (std::size_t index = 0; index < 3; ++index) {
                    const auto& projection = request.ffn_projections[index];
                    if (!projection.tensor || !supported_type(projection.tensor->type) ||
                        projection.tensor->dimensions.size() < 2) return std::nullopt;
                    std::uint64_t rows64 = 1;
                    for (std::size_t dimension = 1; dimension < projection.tensor->dimensions.size(); ++dimension) {
                        if (projection.tensor->dimensions[dimension] == 0 ||
                            rows64 > UINT64_MAX / projection.tensor->dimensions[dimension]) return std::nullopt;
                        rows64 *= projection.tensor->dimensions[dimension];
                    }
                    if (index < 2) {
                        if (projection.tensor->dimensions[0] != hidden_width) return std::nullopt;
                        if (intermediate_width == 0) intermediate_width = static_cast<std::size_t>(rows64);
                        else if (intermediate_width != rows64) return std::nullopt;
                    } else if (projection.tensor->dimensions[0] != intermediate_width || rows64 != hidden_width) {
                        return std::nullopt;
                    }
                    const auto input_width = index < 2 ? hidden_width : intermediate_width;
                    const auto row_bytes = row_bytes_for(projection.tensor->type, input_width);
                    if (row_bytes == 0 || rows64 > projection.weights.size() / row_bytes ||
                        rows64 > properties.limits.maxComputeWorkGroupCount[0]) return std::nullopt;
                    item.ffn_rows[index] = static_cast<std::size_t>(rows64);
                    item.ffn_row_bytes[index] = row_bytes;
                    item.uploads[4 + index] = {projection.weights.data(),
                        projection.weights.first(static_cast<std::size_t>(rows64) * row_bytes)};
                }
                if (intermediate_width == 0 || intermediate_width > UINT32_MAX ||
                    intermediate_width > max_range / (2 * sizeof(float)) || hidden_width > max_range / (2 * sizeof(float)))
                    return std::nullopt;
                if (layer_slot != 0 && intermediate_width != max_intermediate_width) return std::nullopt;
                max_intermediate_width = intermediate_width;
                item.intermediate_width = intermediate_width;

                item.auxiliary_offset = hidden_width;
                item.auxiliary_size = 2 * head_dimension + q_width + 2 * kv_width + head_dimension;
                const auto residual_offset = hidden_width + item.auxiliary_size;
                item.residual_offset = residual_offset;
                item.attention_norm_offset = residual_offset + hidden_width;
                item.ffn_norm_offset = item.attention_norm_offset + hidden_width;
                item.output_norm_offset = item.ffn_norm_offset + hidden_width;
                if (item.auxiliary_offset > max_range / sizeof(float) ||
                    item.auxiliary_size > max_range / sizeof(float) - item.auxiliary_offset ||
                    item.output_norm_offset > max_range / sizeof(float) -
                        (calculate_logits && layer_slot + 1 == hidden_layer_count ? hidden_width : 0))
                    return std::nullopt;

                const auto host_value_count = item.output_norm_offset +
                    (calculate_logits && layer_slot + 1 == hidden_layer_count ? hidden_width : 0);
                item.host_values.assign(host_value_count, 0.0f);
                if (layer_slot == 0) {
                    std::copy(first_residual.begin(), first_residual.end(),
                              item.host_values.begin() + static_cast<std::ptrdiff_t>(item.residual_offset));
                }
                std::copy(request.attention_norm.begin(), request.attention_norm.end(),
                          item.host_values.begin() + static_cast<std::ptrdiff_t>(item.attention_norm_offset));
                const auto aux = item.host_values.begin() + static_cast<std::ptrdiff_t>(item.auxiliary_offset);
                auto copy_aux = [&](std::span<const float> source, std::size_t offset) {
                    if (!source.empty()) std::copy(source.begin(), source.end(), aux + static_cast<std::ptrdiff_t>(offset));
                };
                copy_aux(request.q_norm, 0);
                copy_aux(request.k_norm, head_dimension);
                const auto q_bias_offset = 2 * head_dimension;
                const auto k_bias_offset = q_bias_offset + q_width;
                const auto v_bias_offset = k_bias_offset + kv_width;
                const auto rope_offset = v_bias_offset + kv_width;
                copy_aux(request.q_bias, q_bias_offset);
                copy_aux(request.k_bias, k_bias_offset);
                copy_aux(request.v_bias, v_bias_offset);
                for (std::size_t i = 0; i < head_dimension / 2; ++i) {
                    const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dimension);
                    const float angle = static_cast<float>(position) / std::pow(rope_frequency_base, exponent);
                    item.host_values[item.auxiliary_offset + rope_offset + i] = std::cos(angle);
                    item.host_values[item.auxiliary_offset + rope_offset + head_dimension / 2 + i] = std::sin(angle);
                }
                const auto ffn_norm_offset = item.ffn_norm_offset;
                std::copy(request.ffn_norm.begin(), request.ffn_norm.end(),
                          item.host_values.begin() + static_cast<std::ptrdiff_t>(ffn_norm_offset));
                if (calculate_logits && layer_slot + 1 == hidden_layer_count)
                    std::copy(output_norm.begin(), output_norm.end(),
                              item.host_values.begin() + static_cast<std::ptrdiff_t>(item.output_norm_offset));
                item.ffn_norm_offset = ffn_norm_offset;
                item.host_bytes = item.host_values.size() * sizeof(float);
                if (item.host_bytes > max_range || item.qkv_bytes > max_range || item.q_bytes > max_range ||
                    max_context > max_range / item.kv_bytes) return std::nullopt;
                for (std::size_t projection = 0; projection < projection_count; ++projection)
                    all_uploads[layer_slot * projection_count + projection] = item.uploads[projection];
            }

            const auto hidden_bytes = hidden_width * sizeof(float);
            const auto cache_bytes = max_context * prepared[0].kv_bytes;
            const auto final_bytes = hidden_bytes + 2 * prepared[0].kv_bytes;
            if (final_bytes > max_range) return std::nullopt;
            if (capture_layer_outputs && hidden_bytes > std::numeric_limits<std::size_t>::max() / hidden_layer_count)
                return std::nullopt;
            const auto layer_trace_bytes = capture_layer_outputs ? hidden_bytes * hidden_layer_count : 0;
            for (const auto& item : prepared)
                if (item.kv_bytes != prepared[0].kv_bytes ||
                    item.auxiliary_size != prepared[0].auxiliary_size) return std::nullopt;
            if (prepared[0].kv_bytes > max_range / (2 * (hidden_layer_count - 1))) return std::nullopt;
            const auto chain_result_bytes = 2 * prepared[0].kv_bytes * (hidden_layer_count - 1);
            const auto logits_bytes = logits_rows * sizeof(float);
            if (calculate_logits && logits_bytes > max_range) return std::nullopt;

            std::size_t required_weight_bytes = 0;
            for (const auto& upload : all_uploads) {
                if (weight_buffers.contains(upload.key)) continue;
                if (!upload.key || upload.bytes.empty() || rejected_weights.contains(upload.key) ||
                    upload.bytes.size() > effective_weight_budget -
                        std::min(effective_weight_budget, resident_weight_bytes + required_weight_bytes) ||
                    upload.bytes.size() > std::numeric_limits<std::size_t>::max() - required_weight_bytes)
                    return std::nullopt;
                required_weight_bytes += upload.bytes.size();
            }

            const auto last_layer = layers.back().layer;
            if (device_kv_caches.size() <= last_layer) device_kv_caches.resize(last_layer + 1);
            for (const auto& layer : layers) {
                auto& cache = device_kv_caches[layer.layer];
                if (cache.disabled || cache.length != position || (cache.capacity < max_context && position != 0))
                    return std::nullopt;
                if (cache.capacity < max_context) {
                    if (memory_budget_supported) refresh_memory_budget();
                    const auto available = memory_budget_supported ? available_local_memory :
                        (local_memory > current_device_local_bytes ? local_memory - current_device_local_bytes : 0);
                    const auto safe_available = available - available / 4;
                    if (cache_bytes > safe_available / 2) return std::nullopt;
                    auto keys = create_buffer(cache_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                    auto values = create_buffer(cache_bytes,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, false);
                    cache.keys = keys;
                    cache.values = values;
                    cache.capacity = max_context;
                }
            }

            ensure_host_buffer(input, prepared[0].host_bytes);
            for (std::size_t slot = 1; slot < hidden_layer_count; ++slot)
                ensure_host_buffer(chain_inputs[slot - 1], prepared[slot].host_bytes);
            ensure_host_buffer(output, final_bytes);
            ensure_host_buffer(pair_output, chain_result_bytes);
            if (calculate_logits) ensure_host_buffer(logits_output, logits_bytes);
            if (capture_layer_outputs) ensure_host_buffer(layer_trace, layer_trace_bytes);
            ensure_device_buffer(qkv_workspace,
                std::max(prepared[0].qkv_bytes, 2 * hidden_bytes));
            ensure_device_buffer(temporary,
                std::max(prepared[0].qkv_bytes, 2 * max_intermediate_width * sizeof(float)));
            ensure_device_buffer(hidden_pair, hidden_bytes);
            ensure_device_buffer(norm_pair, 2 * hidden_bytes);
            std::memcpy(input.mapped, prepared[0].host_values.data(), prepared[0].host_bytes);
            for (std::size_t slot = 1; slot < hidden_layer_count; ++slot)
                std::memcpy(chain_inputs[slot - 1].mapped, prepared[slot].host_values.data(),
                            prepared[slot].host_bytes);

            auto uploaded = ensure_weights_batch(all_uploads);
            auto write_set = [&](VkDescriptorSet set, const VkDescriptorBufferInfo (&infos)[4]) {
                VkWriteDescriptorSet writes[4]{};
                for (std::uint32_t binding = 0; binding < 4; ++binding) {
                    writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[binding].dstSet = set;
                    writes[binding].dstBinding = binding;
                    writes[binding].descriptorCount = 1;
                    writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[binding].pBufferInfo = &infos[binding];
                }
                vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
            };
            auto set_projection = [&](VkDescriptorSet set, Buffer& weights, std::size_t rows,
                                      std::size_t row_bytes, Buffer& activation, VkDeviceSize activation_offset,
                                      VkDeviceSize activation_range, Buffer& result, VkDeviceSize result_offset,
                                      VkDeviceSize result_range, Buffer& dummy) {
                const VkDescriptorBufferInfo infos[4]{
                    {weights.handle, 0, rows * row_bytes},
                    {activation.handle, activation_offset, activation_range},
                    {result.handle, result_offset, result_range},
                    {dummy.handle, 0, dummy.size}};
                write_set(set, infos);
            };

            for (std::size_t slot = 0; slot < hidden_layer_count; ++slot) {
                const auto& layer = layers[slot];
                const auto& item = prepared[slot];
                const auto sets = slot == 0
                    ? std::span<const VkDescriptorSet>(descriptor_sets)
                    : std::span<const VkDescriptorSet>(chain_descriptor_sets).subspan((slot - 1) * 11, 11);
                auto& request_activation = norm_pair;
                const VkDeviceSize activation_offset = hidden_bytes;
                auto& host_buffer = slot == 0 ? input : chain_inputs[slot - 1];
                for (std::size_t index = 0; index < 3; ++index) {
                    auto& weights = *uploaded[slot * projection_count + index];
                    const auto& work = item.qkv_work[index];
                    set_projection(sets[index], weights, work.rows, work.row_bytes,
                                   request_activation, activation_offset,
                                   hidden_bytes, qkv_workspace, 0, item.qkv_bytes,
                                   host_buffer);
                }
                const VkDescriptorBufferInfo transform_infos[4]{
                    {qkv_workspace.handle, 0, item.qkv_bytes},
                    {host_buffer.handle, 0, item.host_bytes},
                    {temporary.handle, 0, item.qkv_bytes},
                    {host_buffer.handle, 0, item.host_bytes}};
                write_set(sets[3], transform_infos);
                const auto& cache = device_kv_caches[layer.layer];
                const VkDescriptorBufferInfo attention_infos[4]{
                    {temporary.handle, 0, item.q_bytes},
                    {cache.keys.handle, 0, (position + 1) * item.kv_bytes},
                    {cache.values.handle, 0, (position + 1) * item.kv_bytes},
                    {qkv_workspace.handle, 0, item.q_bytes}};
                const auto attention_set = slot == 0 ? attention_descriptor_set :
                    chain_attention_descriptor_sets[slot - 1];
                write_set(attention_set, attention_infos);
                auto& output_weights = *uploaded[slot * projection_count + 3];
                const auto& output_tensor = *layer.output_projection;
                const auto output_row_bytes = row_bytes_for(output_tensor.type, item.q_width);
                set_projection(sets[4], output_weights, hidden_width, output_row_bytes,
                               qkv_workspace, 0, item.q_bytes, temporary, 0, hidden_bytes,
                               host_buffer);
                auto& gate_weights = *uploaded[slot * projection_count + 4];
                auto& up_weights = *uploaded[slot * projection_count + 5];
                auto& down_weights = *uploaded[slot * projection_count + 6];
                const VkDescriptorBufferInfo rms_infos[4]{
                    {temporary.handle, 0, hidden_bytes},
                    {host_buffer.handle, 0, item.host_bytes},
                    {qkv_workspace.handle, 0, 2 * hidden_bytes},
                    {slot == 0 ? input.handle : norm_pair.handle, VkDeviceSize{0},
                     slot == 0 ? item.host_bytes : hidden_bytes}};
                write_set(sets[5], rms_infos);
                set_projection(sets[6], gate_weights, item.ffn_rows[0], item.ffn_row_bytes[0],
                               qkv_workspace, hidden_bytes, hidden_bytes, temporary, 0,
                               2 * max_intermediate_width * sizeof(float), host_buffer);
                set_projection(sets[7], up_weights, item.ffn_rows[1], item.ffn_row_bytes[1],
                               qkv_workspace, hidden_bytes, hidden_bytes, temporary, 0,
                               2 * max_intermediate_width * sizeof(float), host_buffer);
                const VkDescriptorBufferInfo silu_infos[4]{
                    {temporary.handle, 0, 2 * max_intermediate_width * sizeof(float)},
                    {qkv_workspace.handle, hidden_bytes, hidden_bytes},
                    {temporary.handle, 0, 2 * max_intermediate_width * sizeof(float)},
                    {host_buffer.handle, 0, item.host_bytes}};
                write_set(sets[8], silu_infos);
                const bool is_last_layer = slot + 1 == hidden_layer_count;
                auto& hidden_output = is_last_layer ? output : hidden_pair;
                set_projection(sets[9], down_weights, hidden_width, item.ffn_row_bytes[2],
                               temporary, 0, 2 * max_intermediate_width * sizeof(float), output, 0,
                               hidden_bytes, host_buffer);
                const VkDescriptorBufferInfo add_infos[4]{
                    {output.handle, 0, hidden_bytes},
                    {qkv_workspace.handle, 0, hidden_bytes},
                    {hidden_output.handle, 0, hidden_bytes},
                    {host_buffer.handle, 0, item.host_bytes}};
                write_set(sets[10], add_infos);
            }
            if (calculate_logits) {
                const auto last_slot = hidden_layer_count - 1;
                auto& final_host = last_slot == 0 ? input : chain_inputs[last_slot - 1];
                const auto& final_item = prepared[last_slot];
                const VkDescriptorBufferInfo final_norm_infos[4]{
                    {output.handle, 0, hidden_bytes},
                    {final_host.handle, 0, final_item.host_bytes},
                    {qkv_workspace.handle, 0, hidden_bytes},
                    {final_host.handle, 0, final_item.host_bytes}};
                write_set(final_norm_descriptor_set, final_norm_infos);
                const auto& logits_weights = *uploaded.back();
                const auto chunk_count = (logits_rows + logits_rows_per_dispatch - 1) /
                    logits_rows_per_dispatch;
                for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                    const auto first_row = chunk * logits_rows_per_dispatch;
                    const auto row_count = std::min(logits_rows_per_dispatch, logits_rows - first_row);
                    const VkDescriptorBufferInfo logits_infos[4]{
                        {logits_weights.handle, first_row * logits_row_bytes, row_count * logits_row_bytes},
                        {qkv_workspace.handle, 0, hidden_bytes},
                        {logits_output.handle, 0, logits_bytes},
                        {final_host.handle, 0, final_item.host_bytes}};
                    write_set(logits_descriptor_sets[chunk], logits_infos);
                }
            }
            for (std::size_t slot = 1; slot < hidden_layer_count; ++slot) {
                const VkDescriptorBufferInfo input_norm_infos[4]{
                    {hidden_pair.handle, 0, hidden_bytes},
                    {chain_inputs[slot - 1].handle, 0, prepared[slot].host_bytes},
                    {norm_pair.handle, 0, 2 * hidden_bytes},
                    {hidden_pair.handle, 0, hidden_bytes}};
                write_set(chain_input_norm_descriptor_sets[slot - 1], input_norm_infos);
            }
            const VkDescriptorBufferInfo initial_norm_infos[4]{
                {input.handle, 0, prepared[0].host_bytes},
                {input.handle, 0, prepared[0].host_bytes},
                {norm_pair.handle, 0, 2 * hidden_bytes},
                {input.handle, 0, prepared[0].host_bytes}};
            write_set(initial_norm_descriptor_set, initial_norm_infos);

            begin_commands();
            record_weight_upload_barrier();
            std::vector<VkBufferMemoryBarrier> host_barriers(hidden_layer_count);
            std::vector<VkBuffer> host_buffers(hidden_layer_count);
            std::vector<VkDeviceSize> host_sizes(hidden_layer_count);
            host_buffers[0] = input.handle;
            host_sizes[0] = prepared[0].host_bytes;
            for (std::size_t slot = 1; slot < hidden_layer_count; ++slot) {
                host_buffers[slot] = chain_inputs[slot - 1].handle;
                host_sizes[slot] = prepared[slot].host_bytes;
            }
            for (std::uint32_t index = 0; index < host_barriers.size(); ++index) {
                host_barriers[index].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                host_barriers[index].srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
                host_barriers[index].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                host_barriers[index].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barriers[index].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                host_barriers[index].buffer = host_buffers[index];
                host_barriers[index].offset = 0;
                host_barriers[index].size = host_sizes[index];
            }
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, static_cast<std::uint32_t>(host_barriers.size()),
                                 host_barriers.data(), 0, nullptr);

            auto record_layer = [&](std::size_t slot) {
                const auto& layer = layers[slot];
                const auto& item = prepared[slot];
                const auto sets = slot == 0
                    ? std::span<const VkDescriptorSet>(descriptor_sets)
                    : std::span<const VkDescriptorSet>(chain_descriptor_sets).subspan((slot - 1) * 11, 11);
                if (slot > 0) {
                    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_pipeline);
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &chain_input_norm_descriptor_sets[slot - 1], 0, nullptr);
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(item.hidden_width), 0,
                        static_cast<std::uint32_t>(item.attention_norm_offset),
                        std::bit_cast<std::uint32_t>(rms_norm_epsilon), 0, 0, 0, 0};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer, 1, 1, 1);
                    VkMemoryBarrier norm_input_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    norm_input_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                    norm_input_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &norm_input_barrier,
                                         0, nullptr, 0, nullptr);
                }

                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                for (std::size_t index = 0; index < 3; ++index) {
                    const auto& work = item.qkv_work[index];
                    const auto& tensor = *work.tensor;
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &sets[index], 0, nullptr);
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(item.hidden_width), static_cast<std::uint32_t>(work.rows),
                        tensor.type, static_cast<std::uint32_t>(work.output_base),
                        static_cast<std::uint32_t>(item.packed_width), 1, 0,
                        static_cast<std::uint32_t>(item.hidden_width) | 0x80000000u};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(work.rows), 1, 1);
                }
                VkMemoryBarrier qkv_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                qkv_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                qkv_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &qkv_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, qkv_transform_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &sets[3], 0, nullptr);
                const std::array<std::uint32_t, 8> transform_parameters{
                    static_cast<std::uint32_t>(query_heads), static_cast<std::uint32_t>(kv_heads),
                    static_cast<std::uint32_t>(head_dimension), static_cast<std::uint32_t>(position),
                    static_cast<std::uint32_t>(!layer.q_norm.empty()), std::bit_cast<std::uint32_t>(rms_norm_epsilon),
                    std::bit_cast<std::uint32_t>(rope_frequency_base), static_cast<std::uint32_t>(item.hidden_width)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(transform_parameters), transform_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(std::max(query_heads, kv_heads)), 1, 3);

                VkMemoryBarrier transform_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                transform_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                transform_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &transform_barrier, 0, nullptr, 0, nullptr);
                auto& cache = device_kv_caches[layer.layer];
                const VkBufferCopy save_key{item.q_bytes, position * item.kv_bytes, item.kv_bytes};
                const VkBufferCopy save_value{item.q_bytes + item.kv_bytes, position * item.kv_bytes, item.kv_bytes};
                vkCmdCopyBuffer(command_buffer, temporary.handle, cache.keys.handle, 1, &save_key);
                vkCmdCopyBuffer(command_buffer, temporary.handle, cache.values.handle, 1, &save_value);
                if (slot + 1 < hidden_layer_count) {
                    const auto host_offset = static_cast<VkDeviceSize>(slot * 2 * item.kv_bytes);
                    const VkBufferCopy read_key{item.q_bytes, host_offset, item.kv_bytes};
                    const VkBufferCopy read_value{item.q_bytes + item.kv_bytes,
                                                  host_offset + item.kv_bytes, item.kv_bytes};
                    vkCmdCopyBuffer(command_buffer, temporary.handle, pair_output.handle, 1, &read_key);
                    vkCmdCopyBuffer(command_buffer, temporary.handle, pair_output.handle, 1, &read_value);
                } else {
                    const VkBufferCopy read_key{item.q_bytes, hidden_bytes, item.kv_bytes};
                    const VkBufferCopy read_value{item.q_bytes + item.kv_bytes, hidden_bytes + item.kv_bytes, item.kv_bytes};
                    vkCmdCopyBuffer(command_buffer, temporary.handle, output.handle, 1, &read_key);
                    vkCmdCopyBuffer(command_buffer, temporary.handle, output.handle, 1, &read_value);
                }
                VkMemoryBarrier cache_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                cache_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cache_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &cache_barrier, 0, nullptr, 0, nullptr);

                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, attention_pipeline);
                const auto attention_set = slot == 0 ? attention_descriptor_set :
                    chain_attention_descriptor_sets[slot - 1];
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, attention_pipeline_layout,
                                        0, 1, &attention_set, 0, nullptr);
                const std::array<std::uint32_t, 5> attention_parameters{
                    static_cast<std::uint32_t>(query_heads), static_cast<std::uint32_t>(kv_heads),
                    static_cast<std::uint32_t>(head_dimension), static_cast<std::uint32_t>(position), 1};
                vkCmdPushConstants(command_buffer, attention_pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(attention_parameters), attention_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(query_heads), 1, 1);
                VkMemoryBarrier attention_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                attention_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                attention_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &attention_barrier,
                                     0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &sets[4], 0, nullptr);
                const std::array<std::uint32_t, 8> output_parameters{
                    static_cast<std::uint32_t>(item.q_width), static_cast<std::uint32_t>(item.hidden_width),
                    layer.output_projection->type, 0, static_cast<std::uint32_t>(item.hidden_width), 1, 0,
                    static_cast<std::uint32_t>(item.q_width) | 0x80000000u};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(output_parameters), output_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(item.hidden_width), 1, 1);

                VkMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &output_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &sets[5], 0, nullptr);
                const std::array<std::uint32_t, 8> rms_parameters{
                    static_cast<std::uint32_t>(item.hidden_width),
                    static_cast<std::uint32_t>(slot == 0 ? item.residual_offset : 0),
                    static_cast<std::uint32_t>(slot == 0 ? item.ffn_norm_offset : item.ffn_norm_offset),
                    std::bit_cast<std::uint32_t>(rms_norm_epsilon), slot == 0 ? 0u : 2u, 0, 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(rms_parameters), rms_parameters.data());
                vkCmdDispatch(command_buffer, 1, 1, 1);
                VkMemoryBarrier norm_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                norm_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                norm_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &norm_barrier, 0, nullptr, 0, nullptr);

                for (std::size_t projection = 0; projection < 2; ++projection) {
                    const auto& tensor = *layer.ffn_projections[projection].tensor;
                    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &sets[6 + projection], 0, nullptr);
                    const std::array<std::uint32_t, 8> parameters{
                        static_cast<std::uint32_t>(item.hidden_width), static_cast<std::uint32_t>(item.ffn_rows[projection]),
                        tensor.type, static_cast<std::uint32_t>(projection * item.intermediate_width),
                        static_cast<std::uint32_t>(2 * item.intermediate_width), 1, 0,
                        static_cast<std::uint32_t>(item.hidden_width)};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(parameters), parameters.data());
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(item.ffn_rows[projection]), 1, 1);
                }
                VkMemoryBarrier activation_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                activation_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                activation_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &activation_barrier,
                                     0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, silu_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &sets[8], 0, nullptr);
                const std::array<std::uint32_t, 4> silu_parameters{
                    static_cast<std::uint32_t>(item.intermediate_width), 1, 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(silu_parameters), silu_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((item.intermediate_width + 127) / 128), 1, 1);
                VkMemoryBarrier down_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                down_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                down_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &down_barrier, 0, nullptr, 0, nullptr);
                const auto& down_tensor = *layer.ffn_projections[2].tensor;
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &sets[9], 0, nullptr);
                const std::array<std::uint32_t, 8> down_parameters{
                    static_cast<std::uint32_t>(item.intermediate_width), static_cast<std::uint32_t>(item.hidden_width),
                    down_tensor.type, 0, static_cast<std::uint32_t>(item.hidden_width), 1, 0,
                    static_cast<std::uint32_t>(item.intermediate_width)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(down_parameters), down_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(item.hidden_width), 1, 1);
                VkMemoryBarrier add_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                add_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                add_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &add_barrier, 0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &sets[10], 0, nullptr);
                const std::array<std::uint32_t, 8> add_parameters{
                    static_cast<std::uint32_t>(item.hidden_width), 0, 0, 0, 1, 0, 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(add_parameters), add_parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>((item.hidden_width + 127) / 128), 1, 1);
            };

            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &initial_norm_descriptor_set, 0, nullptr);
            const std::array<std::uint32_t, 8> initial_norm_parameters{
                static_cast<std::uint32_t>(prepared[0].hidden_width),
                static_cast<std::uint32_t>(prepared[0].residual_offset),
                static_cast<std::uint32_t>(prepared[0].attention_norm_offset),
                std::bit_cast<std::uint32_t>(rms_norm_epsilon), 3, 0, 0, 0};
            vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(initial_norm_parameters), initial_norm_parameters.data());
            vkCmdDispatch(command_buffer, 1, 1, 1);
            VkMemoryBarrier initial_norm_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            initial_norm_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            initial_norm_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &initial_norm_barrier,
                                 0, nullptr, 0, nullptr);

            auto capture_layer_output = [&](std::size_t slot) {
                if (!capture_layer_outputs) return;
                VkMemoryBarrier trace_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                trace_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                trace_barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &trace_barrier,
                                     0, nullptr, 0, nullptr);
                const auto source = slot + 1 == hidden_layer_count ? output.handle : hidden_pair.handle;
                const VkBufferCopy copy{0, static_cast<VkDeviceSize>(slot * hidden_bytes), hidden_bytes};
                vkCmdCopyBuffer(command_buffer, source, layer_trace.handle, 1, &copy);
            };

            record_layer(0);
            capture_layer_output(0);
            for (std::size_t slot = 1; slot < hidden_layer_count; ++slot) {
                VkMemoryBarrier hidden_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                hidden_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                hidden_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &hidden_barrier,
                                     0, nullptr, 0, nullptr);
                record_layer(slot);
                capture_layer_output(slot);
            }

            if (calculate_logits) {
                VkMemoryBarrier final_hidden_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                final_hidden_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                final_hidden_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &final_hidden_barrier,
                                     0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, residual_rms_pipeline);
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &final_norm_descriptor_set, 0, nullptr);
                const std::array<std::uint32_t, 8> final_norm_parameters{
                    static_cast<std::uint32_t>(hidden_width), 0,
                    static_cast<std::uint32_t>(prepared.back().output_norm_offset),
                    std::bit_cast<std::uint32_t>(rms_norm_epsilon), 4, 0, 0, 0};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(final_norm_parameters), final_norm_parameters.data());
                vkCmdDispatch(command_buffer, 1, 1, 1);
                VkMemoryBarrier final_norm_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                final_norm_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                final_norm_barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &final_norm_barrier,
                                     0, nullptr, 0, nullptr);
                vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
                const auto& tensor = *logits_projection->tensor;
                const auto chunk_count = (logits_rows + logits_rows_per_dispatch - 1) /
                    logits_rows_per_dispatch;
                for (std::size_t chunk = 0; chunk < chunk_count; ++chunk) {
                    const auto first_row = chunk * logits_rows_per_dispatch;
                    const auto row_count = std::min(logits_rows_per_dispatch, logits_rows - first_row);
                    const auto set = logits_descriptor_sets[chunk];
                    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                            0, 1, &set, 0, nullptr);
                    const std::array<std::uint32_t, 8> logits_parameters{
                        static_cast<std::uint32_t>(hidden_width), static_cast<std::uint32_t>(row_count),
                        tensor.type, static_cast<std::uint32_t>(first_row),
                        static_cast<std::uint32_t>(logits_rows), 1, 0,
                        static_cast<std::uint32_t>(hidden_width)};
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(logits_parameters), logits_parameters.data());
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(row_count), 1, 1);
                }
            }

            std::array<VkBufferMemoryBarrier, 4> result_barriers{};
            std::size_t result_count = 0;
            auto add_result_barrier = [&](VkBuffer buffer, VkDeviceSize size) {
                auto& barrier = result_barriers[result_count++];
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                barrier.buffer = buffer;
                barrier.offset = 0;
                barrier.size = size;
            };
            add_result_barrier(output.handle, final_bytes);
            add_result_barrier(pair_output.handle, chain_result_bytes);
            if (calculate_logits) add_result_barrier(logits_output.handle, logits_bytes);
            if (capture_layer_outputs) add_result_barrier(layer_trace.handle, layer_trace_bytes);
            vkCmdPipelineBarrier(command_buffer,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr,
                                 static_cast<std::uint32_t>(result_count), result_barriers.data(), 0, nullptr);
            submit_commands();
            for (const auto& layer : layers) device_kv_caches[layer.layer].length = position + 1;

            const auto* final_values = static_cast<const float*>(output.mapped);
            const auto* first_values = static_cast<const float*>(pair_output.mapped);
            VulkanDecodeChainResult result;
            result.output.assign(final_values, final_values + hidden_width);
            result.keys.resize(hidden_layer_count);
            result.values.resize(hidden_layer_count);
            for (std::size_t slot = 0; slot < hidden_layer_count; ++slot) {
                const auto* layer_values = slot + 1 < hidden_layer_count
                    ? first_values + slot * 2 * prepared[slot].kv_width
                    : final_values + hidden_width;
                result.keys[slot].assign(layer_values, layer_values + prepared[slot].kv_width);
                result.values[slot].assign(layer_values + prepared[slot].kv_width,
                                           layer_values + 2 * prepared[slot].kv_width);
            }
            if (capture_layer_outputs) {
                const auto* trace_values = static_cast<const float*>(layer_trace.mapped);
                result.layer_outputs.resize(hidden_layer_count);
                for (std::size_t slot = 0; slot < hidden_layer_count; ++slot) {
                    const auto* begin = trace_values + slot * hidden_width;
                    result.layer_outputs[slot].assign(begin, begin + hidden_width);
                }
            }
            if (calculate_logits) {
                const auto* logits_values = static_cast<const float*>(logits_output.mapped);
                result.logits.assign(logits_values, logits_values + logits_rows);
            }
            return result;
        } catch (...) {
            flush_pending_uploads_noexcept();
            for (const auto& layer : layers) {
                if (layer.layer >= device_kv_caches.size()) continue;
                auto& cache = device_kv_caches[layer.layer];
                cache.disabled = true;
                cache.capacity = 0;
                cache.length = 0;
                destroy_buffer(cache.keys);
                destroy_buffer(cache.values);
            }
            return std::nullopt;
        }
    }
};

VulkanBackend::VulkanBackend(std::size_t weight_cache_budget_bytes)
    : impl_(std::make_unique<Impl>(weight_cache_budget_bytes)) {}
VulkanBackend::~VulkanBackend() = default;
const std::string& VulkanBackend::device_name() const noexcept { return impl_->name; }
std::size_t VulkanBackend::device_local_memory_bytes() const noexcept { return impl_->local_memory; }
std::size_t VulkanBackend::device_local_memory_budget_bytes() const noexcept { return impl_->local_memory_budget; }
std::size_t VulkanBackend::device_local_memory_usage_bytes() const noexcept { return impl_->local_memory_usage; }
std::size_t VulkanBackend::available_device_local_memory_bytes() const noexcept { return impl_->available_local_memory; }
bool VulkanBackend::memory_budget_extension_supported() const noexcept { return impl_->memory_budget_supported; }
std::optional<VulkanComputeShaderStatistics> VulkanBackend::quantized_gemv_shader_statistics(
    bool prefill_pipeline) const noexcept {
    const auto pipeline = prefill_pipeline ? impl_->prefill_pipeline : impl_->pipeline;
    if (!impl_->shader_info_supported || !vkGetShaderInfoAMD || pipeline == VK_NULL_HANDLE)
        return std::nullopt;
    VkShaderStatisticsInfoAMD statistics{};
    std::size_t size = sizeof(statistics);
    if (vkGetShaderInfoAMD(impl_->device, pipeline, VK_SHADER_STAGE_COMPUTE_BIT,
                           VK_SHADER_INFO_TYPE_STATISTICS_AMD, &size, &statistics) != VK_SUCCESS ||
        size < sizeof(statistics)) return std::nullopt;
    return VulkanComputeShaderStatistics{
        statistics.resourceUsage.numUsedVgprs,
        statistics.resourceUsage.numUsedSgprs,
        statistics.resourceUsage.ldsUsageSizeInBytes,
        statistics.resourceUsage.scratchMemUsageInBytes,
        {statistics.computeWorkGroupSize[0], statistics.computeWorkGroupSize[1],
         statistics.computeWorkGroupSize[2]}};
}
std::size_t VulkanBackend::weight_cache_budget_bytes() const noexcept { return impl_->effective_weight_budget; }
std::size_t VulkanBackend::cached_weight_bytes() const noexcept { return impl_->resident_weight_bytes; }
std::size_t VulkanBackend::peak_device_local_allocation_bytes() const noexcept { return impl_->peak_device_local_bytes; }
std::size_t VulkanBackend::queue_submission_count() const noexcept { return impl_->queue_submissions; }
std::size_t VulkanBackend::fence_wait_count() const noexcept { return impl_->fence_waits; }
std::size_t VulkanBackend::weight_upload_submission_count() const noexcept {
    return impl_->weight_upload_submissions;
}
void VulkanBackend::reset_submission_counters() noexcept {
    impl_->queue_submissions = 0;
    impl_->fence_waits = 0;
    impl_->weight_upload_submissions = 0;
}
void VulkanBackend::reset_kv_cache() noexcept {
    for (auto& cache : impl_->device_kv_caches) {
        cache.length = 0;
        cache.disabled = false;
    }
}

std::optional<std::vector<float>> VulkanBackend::try_matvec(const TensorInfo& tensor,
                                                            std::span<const std::byte> weights,
                                                            std::span<const float> input) {
    return impl_->matvec(tensor, weights, input);
}

std::optional<std::vector<std::vector<float>>> VulkanBackend::try_matvec_batch(
    std::span<const VulkanMatVecRequest> requests,
    std::span<const float> input) {
    return impl_->matvec_batch(requests, input);
}

std::optional<std::vector<std::vector<float>>> VulkanBackend::try_matvec_token_batch(
    std::span<const VulkanMatVecRequest> requests,
    std::span<const float> token_major_inputs,
    std::size_t token_count,
    std::size_t input_width) {
    return impl_->matvec_token_batch(requests, token_major_inputs, token_count, input_width);
}

std::optional<std::vector<float>> VulkanBackend::try_attention_output_batch(
    std::size_t layer, std::size_t position, std::size_t max_context, std::size_t token_count,
    std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
    std::span<const float> queries, std::span<const float> keys, std::span<const float> values,
    const TensorInfo& output_projection, std::span<const std::byte> output_weights,
    const VulkanFfnRequest* ffn) {
    return impl_->attention_output_batch(layer, position, max_context, token_count,
                                         query_heads, kv_heads, head_dimension,
                                         queries, keys, values, output_projection, output_weights, ffn);
}

std::optional<VulkanQkvAttentionResult> VulkanBackend::try_qkv_attention_output(
    std::size_t layer, std::size_t position, std::size_t max_context, std::size_t token_count,
    std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
    float rms_norm_epsilon, float rope_frequency_base,
    std::span<const VulkanMatVecRequest> qkv_projections,
    std::span<const float> normalized_input,
    std::span<const float> q_norm, std::span<const float> k_norm,
    std::span<const float> q_bias, std::span<const float> k_bias, std::span<const float> v_bias,
    const TensorInfo& output_projection, std::span<const std::byte> output_weights,
    const VulkanFfnRequest* ffn) {
    return impl_->qkv_attention_output(layer, position, max_context, token_count,
        query_heads, kv_heads, head_dimension, rms_norm_epsilon, rope_frequency_base,
        qkv_projections, normalized_input, q_norm, k_norm, q_bias, k_bias, v_bias,
        output_projection, output_weights, ffn);
}

std::optional<VulkanDecodeChainResult> VulkanBackend::try_qwen_decode_chain(
    std::size_t position, std::size_t max_context,
    std::size_t query_heads, std::size_t kv_heads, std::size_t head_dimension,
    float rms_norm_epsilon, float rope_frequency_base,
    std::span<const float> first_residual,
    std::span<const VulkanDecodeLayerRequest> layers,
    bool calculate_logits, std::span<const float> output_norm,
    const VulkanMatVecRequest* logits_projection, bool capture_layer_outputs) {
    return impl_->qwen_decode_chain(position, max_context, query_heads, kv_heads, head_dimension,
        rms_norm_epsilon, rope_frequency_base, first_residual, layers,
        calculate_logits, output_norm, logits_projection, capture_layer_outputs);
}

std::optional<std::vector<float>> VulkanBackend::try_swiglu_down(
    const TensorInfo& gate, std::span<const std::byte> gate_weights,
    const TensorInfo& up, std::span<const std::byte> up_weights,
    const TensorInfo& down, std::span<const std::byte> down_weights,
    std::span<const float> token_major_input,
    std::size_t token_count) {
    return impl_->swiglu_down(gate, gate_weights, up, up_weights, down, down_weights,
                              token_major_input, token_count);
}

} // namespace ynix_ai_engine
