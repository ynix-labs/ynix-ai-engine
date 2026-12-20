#include "ynix_ai_engine/vulkan_backend.hpp"

#define VK_NO_PROTOTYPES
#include <volk.h>

#include "quantized_gemv_spirv.hpp"
#include "silu_gate_spirv.hpp"
#include "causal_attention_spirv.hpp"

#include <algorithm>
#include <array>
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
    std::array<VkDescriptorSet, 4> descriptor_sets{};
    VkDescriptorSet attention_descriptor_set{VK_NULL_HANDLE};
    VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
    VkPipelineLayout attention_pipeline_layout{VK_NULL_HANDLE};
    VkPipeline pipeline{VK_NULL_HANDLE};
    VkPipeline silu_pipeline{VK_NULL_HANDLE};
    VkPipeline attention_pipeline{VK_NULL_HANDLE};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    std::string name;
    std::size_t local_memory{};
    std::size_t local_memory_budget{};
    std::size_t local_memory_usage{};
    std::size_t available_local_memory{};
    bool memory_budget_supported{};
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
    Buffer output;
    Buffer temporary;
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
        const char* enabled_extensions[] = {VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
        if (memory_budget_supported) {
            device_info.enabledExtensionCount = 1;
            device_info.ppEnabledExtensionNames = enabled_extensions;
        }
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

        std::array<VkDescriptorSetLayoutBinding, 3> bindings{};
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
        push_range.size = sizeof(std::array<std::uint32_t, 8>);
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

        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                       static_cast<std::uint32_t>(descriptor_sets.size() * 3 + 4)};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = static_cast<std::uint32_t>(descriptor_sets.size() + 1);
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        check_vk(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        std::array<VkDescriptorSetLayout, 4> set_layouts{};
        set_layouts.fill(descriptor_layout);
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = descriptor_pool;
        set_info.descriptorSetCount = static_cast<std::uint32_t>(descriptor_sets.size());
        set_info.pSetLayouts = set_layouts.data();
        check_vk(vkAllocateDescriptorSets(device, &set_info, descriptor_sets.data()), "vkAllocateDescriptorSets");
        VkDescriptorSetAllocateInfo attention_set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        attention_set_info.descriptorPool = descriptor_pool;
        attention_set_info.descriptorSetCount = 1;
        attention_set_info.pSetLayouts = &attention_descriptor_layout;
        check_vk(vkAllocateDescriptorSets(device, &attention_set_info, &attention_descriptor_set),
                 "vkAllocateDescriptorSets(attention)");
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
        destroy_buffer(output);
        destroy_buffer(temporary);
        if (device != VK_NULL_HANDLE) {
            if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
            if (silu_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, silu_pipeline, nullptr);
            if (attention_pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, attention_pipeline, nullptr);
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
        buffer = create_buffer(needed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }

    void ensure_device_buffer(Buffer& buffer, VkDeviceSize needed) {
        if (buffer.size >= needed) return;
        destroy_buffer(buffer);
        buffer = create_buffer(needed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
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
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            for (std::size_t index = 0; index < work.size(); ++index) {
                const auto& item = work[index];
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_sets[index], 0, nullptr);
                const std::array<std::uint32_t, 8> parameters{
                    static_cast<std::uint32_t>(input_width), static_cast<std::uint32_t>(item.rows),
                    static_cast<std::uint32_t>(item.tensor->type), static_cast<std::uint32_t>(item.output_base),
                    static_cast<std::uint32_t>(total_rows), static_cast<std::uint32_t>(token_count), 0,
                    static_cast<std::uint32_t>(input_width) | 0x80000000u};
                const auto token_tiles = (token_count + 7) / 8;
                const auto max_tiles_per_dispatch = static_cast<std::size_t>(properties.limits.maxComputeWorkGroupCount[1]);
                for (std::size_t first_tile = 0; first_tile < token_tiles; first_tile += max_tiles_per_dispatch) {
                    auto tile_parameters = parameters;
                    tile_parameters[6] = static_cast<std::uint32_t>(first_tile);
                    vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0, sizeof(tile_parameters), tile_parameters.data());
                    const auto tile_count = std::min(max_tiles_per_dispatch, token_tiles - first_tile);
                    vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(item.rows),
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
        const TensorInfo& output_tensor, std::span<const std::byte> output_weights) {
        if (query_heads == 0 || kv_heads == 0 || head_dimension == 0 || query_heads % kv_heads != 0 ||
            token_count == 0 || token_count > 128 || max_context == 0 || max_context > 4096 ||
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

        try {
            if (device_kv_caches.size() <= layer) device_kv_caches.resize(layer + 1);
            auto& cache = device_kv_caches[layer];
            if (cache.disabled || cache.length != position) return std::nullopt;
            // Growing a cache mid-sequence would need to preserve its prefix.
            // The runtime fixes this capacity before prefill; decline unusual
            // direct calls instead of silently dropping earlier K/V entries.
            if (cache.capacity < max_context && position != 0) return std::nullopt;
            const auto required_weight_bytes = rows * row_bytes;
            if (!weight_buffers.contains(output_weights.data()) &&
                (rejected_weights.contains(output_weights.data()) ||
                 required_weight_bytes > effective_weight_budget -
                     std::min(effective_weight_budget, resident_weight_bytes))) {
                cache.disabled = true;
                return std::nullopt;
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
            const auto output_values = rows * token_count;
            const auto output_bytes = output_values * sizeof(float);
            ensure_host_buffer(input, input_bytes);
            ensure_host_buffer(output, output_bytes);
            ensure_device_buffer(temporary, attention_bytes);
            auto* mapped = static_cast<float*>(input.mapped);
            std::memcpy(mapped, queries.data(), query_bytes);
            std::memcpy(reinterpret_cast<std::byte*>(mapped) + query_bytes, keys.data(), kv_bytes);
            std::memcpy(reinterpret_cast<std::byte*>(mapped) + query_bytes + kv_bytes, values.data(), kv_bytes);
            const std::array<WeightUploadRequest, 1> upload_request{{
                {output_weights.data(), output_weights.first(rows * row_bytes)}}};
            auto& weight_buffer = *ensure_weights_batch(upload_request)[0];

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
            vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                    0, 1, &descriptor_sets[0], 0, nullptr);
            const auto token_tiles = (token_count + 7) / 8;
            const auto max_tiles_per_dispatch = static_cast<std::size_t>(properties.limits.maxComputeWorkGroupCount[1]);
            for (std::size_t first_tile = 0; first_tile < token_tiles; first_tile += max_tiles_per_dispatch) {
                const std::array<std::uint32_t, 8> projection_parameters{
                    static_cast<std::uint32_t>(query_width), static_cast<std::uint32_t>(rows), output_tensor.type,
                    0, static_cast<std::uint32_t>(rows), static_cast<std::uint32_t>(token_count),
                    static_cast<std::uint32_t>(first_tile), static_cast<std::uint32_t>(query_width) | 0x80000000u};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(projection_parameters), projection_parameters.data());
                const auto tile_count = std::min(max_tiles_per_dispatch, token_tiles - first_tile);
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(rows),
                              static_cast<std::uint32_t>(tile_count), 1);
            }
            VkBufferMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
            output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            output_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            output_barrier.buffer = output.handle;
            output_barrier.offset = 0;
            output_barrier.size = output_bytes;
            vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &output_barrier, 0, nullptr);
            submit_commands();
            cache.length = position + token_count;
            std::vector<float> result(output_values);
            std::memcpy(result.data(), output.mapped, output_bytes);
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
    const TensorInfo& output_projection, std::span<const std::byte> output_weights) {
    return impl_->attention_output_batch(layer, position, max_context, token_count,
                                         query_heads, kv_heads, head_dimension,
                                         queries, keys, values, output_projection, output_weights);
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
