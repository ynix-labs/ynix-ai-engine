#include "ynix_ai_engine/vulkan_backend.hpp"

#define VK_NO_PROTOTYPES
#include <volk.h>

#include "quantized_gemv_spirv.hpp"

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
};

} // namespace

struct VulkanBackend::Impl {
    VkInstance instance{VK_NULL_HANDLE};
    VkPhysicalDevice physical_device{VK_NULL_HANDLE};
    VkDevice device{VK_NULL_HANDLE};
    VkQueue queue{VK_NULL_HANDLE};
    VkFence submit_fence{VK_NULL_HANDLE};
    std::uint32_t queue_family{};
    VkCommandPool command_pool{VK_NULL_HANDLE};
    VkCommandBuffer command_buffer{VK_NULL_HANDLE};
    VkDescriptorSetLayout descriptor_layout{VK_NULL_HANDLE};
    VkDescriptorPool descriptor_pool{VK_NULL_HANDLE};
    VkDescriptorSet descriptor_set{VK_NULL_HANDLE};
    VkPipelineLayout pipeline_layout{VK_NULL_HANDLE};
    VkPipeline pipeline{VK_NULL_HANDLE};
    VkPhysicalDeviceProperties properties{};
    VkPhysicalDeviceMemoryProperties memory_properties{};
    std::string name;
    std::size_t local_memory{};
    std::size_t configured_weight_budget{};
    std::size_t effective_weight_budget{};
    std::size_t resident_weight_bytes{};
    Buffer staging;
    Buffer input;
    Buffer output;
    std::unordered_map<const std::byte*, Buffer> weight_buffers;
    std::unordered_map<const std::byte*, bool> rejected_weights;
    VkDeviceSize staging_capacity{16u * 1024u * 1024u};

    explicit Impl(std::size_t weight_budget) : configured_weight_budget(weight_budget) {
        try { initialize(); }
        catch (...) { cleanup(); throw; }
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
            }
        }
        if (physical_device == VK_NULL_HANDLE) throw std::runtime_error("Vulkan nao encontrou fila compute");
        name = properties.deviceName;
        vkGetPhysicalDeviceMemoryProperties(physical_device, &memory_properties);
        for (std::uint32_t i = 0; i < memory_properties.memoryHeapCount; ++i) {
            if ((memory_properties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
                local_memory += static_cast<std::size_t>(memory_properties.memoryHeaps[i].size);
        }
        effective_weight_budget = configured_weight_budget != 0
            ? configured_weight_budget
            : local_memory - local_memory / 4;

        const float priority = 1.0f;
        VkDeviceQueueCreateInfo queue_info{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue_info.queueFamilyIndex = queue_family;
        queue_info.queueCount = 1;
        queue_info.pQueuePriorities = &priority;
        VkDeviceCreateInfo device_info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        device_info.queueCreateInfoCount = 1;
        device_info.pQueueCreateInfos = &queue_info;
        check_vk(vkCreateDevice(physical_device, &device_info, nullptr, &device), "vkCreateDevice");
        volkLoadDevice(device);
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

        VkPushConstantRange push_range{};
        push_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        push_range.offset = 0;
        push_range.size = sizeof(std::array<std::uint32_t, 4>);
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

        VkDescriptorPoolSize pool_size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 3};
        VkDescriptorPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool_info.maxSets = 1;
        pool_info.poolSizeCount = 1;
        pool_info.pPoolSizes = &pool_size;
        check_vk(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptor_pool), "vkCreateDescriptorPool");
        VkDescriptorSetAllocateInfo set_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        set_info.descriptorPool = descriptor_pool;
        set_info.descriptorSetCount = 1;
        set_info.pSetLayouts = &descriptor_layout;
        check_vk(vkAllocateDescriptorSets(device, &set_info, &descriptor_set), "vkAllocateDescriptorSets");
        staging = create_buffer(staging_capacity,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }

    ~Impl() { cleanup(); }

    void cleanup() noexcept {
        if (device != VK_NULL_HANDLE) vkDeviceWaitIdle(device);
        for (auto& [_, buffer] : weight_buffers) destroy_buffer(buffer);
        destroy_buffer(staging);
        destroy_buffer(input);
        destroy_buffer(output);
        if (device != VK_NULL_HANDLE) {
            if (descriptor_pool != VK_NULL_HANDLE) vkDestroyDescriptorPool(device, descriptor_pool, nullptr);
            if (pipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, pipeline, nullptr);
            if (pipeline_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
            if (descriptor_layout != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(device, descriptor_layout, nullptr);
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
            check_vk(vkAllocateMemory(device, &allocation, nullptr, &result.memory), "vkAllocateMemory");
            check_vk(vkBindBufferMemory(device, result.handle, result.memory, 0), "vkBindBufferMemory");
            if (map) check_vk(vkMapMemory(device, result.memory, 0, VK_WHOLE_SIZE, 0, &result.mapped), "vkMapMemory");
        } catch (...) {
            if (result.mapped) vkUnmapMemory(device, result.memory);
            if (result.memory != VK_NULL_HANDLE) vkFreeMemory(device, result.memory, nullptr);
            if (result.handle != VK_NULL_HANDLE) vkDestroyBuffer(device, result.handle, nullptr);
            throw;
        }
        return result;
    }

    void destroy_buffer(Buffer& buffer) noexcept {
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
        buffer = create_buffer(needed, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, true);
    }

    void begin_commands() {
        check_vk(vkResetCommandBuffer(command_buffer, 0), "vkResetCommandBuffer");
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check_vk(vkBeginCommandBuffer(command_buffer, &begin), "vkBeginCommandBuffer");
    }

    void submit_commands() {
        check_vk(vkEndCommandBuffer(command_buffer), "vkEndCommandBuffer");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command_buffer;
        check_vk(vkResetFences(device, 1, &submit_fence), "vkResetFences");
        check_vk(vkQueueSubmit(queue, 1, &submit, submit_fence), "vkQueueSubmit");
        check_vk(vkWaitForFences(device, 1, &submit_fence, VK_TRUE, UINT64_MAX), "vkWaitForFences");
    }

    Buffer& ensure_weights(const std::byte* key, std::span<const std::byte> bytes) {
        if (const auto found = weight_buffers.find(key); found != weight_buffers.end()) return found->second;
        if (rejected_weights.contains(key)) throw std::runtime_error("tensor ja marcado para fallback CPU");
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
                submit_commands();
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

    std::optional<std::vector<float>> matvec(const TensorInfo& tensor,
                                             std::span<const std::byte> bytes,
                                             std::span<const float> values) {
        if (tensor.type != 12 && tensor.type != 14) return std::nullopt;
        if (tensor.dimensions.size() < 2) return std::nullopt;
        const auto width = static_cast<std::size_t>(tensor.dimensions[0]);
        std::uint64_t row_count64 = 1;
        for (std::size_t i = 1; i < tensor.dimensions.size(); ++i) row_count64 *= tensor.dimensions[i];
        if (width == 0 || width != values.size() || width % 256 != 0 || row_count64 > UINT32_MAX)
            return std::nullopt;
        const auto rows = static_cast<std::size_t>(row_count64);
        const auto block_bytes = tensor.type == 12 ? std::size_t{144} : std::size_t{210};
        const auto row_bytes = width / 256 * block_bytes;
        if (row_bytes == 0 || rows > bytes.size() / row_bytes) return std::nullopt;
        try {
            auto& weight_buffer = ensure_weights(bytes.data(), bytes.first(rows * row_bytes));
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

            for (std::size_t base_row = 0; base_row < rows; base_row += rows_per_dispatch) {
                const auto count = std::min(rows_per_dispatch, rows - base_row);
                const VkDeviceSize weight_offset = base_row * row_bytes;
                const VkDeviceSize weight_range = count * row_bytes;
                VkDescriptorBufferInfo descriptors[3]{{weight_buffer.handle, weight_offset, weight_range},
                    {input.handle, 0, input_bytes}, {output.handle, 0, output_bytes}};
                VkWriteDescriptorSet writes[3]{};
                for (std::uint32_t i = 0; i < 3; ++i) {
                    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    writes[i].dstSet = descriptor_set;
                    writes[i].dstBinding = i;
                    writes[i].descriptorCount = 1;
                    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    writes[i].pBufferInfo = &descriptors[i];
                }
                vkUpdateDescriptorSets(device, 3, writes, 0, nullptr);
                begin_commands();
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
                vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout,
                                        0, 1, &descriptor_set, 0, nullptr);
                const std::array<std::uint32_t, 4> parameters{
                    static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(count),
                    static_cast<std::uint32_t>(tensor.type), static_cast<std::uint32_t>(base_row)};
                vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0, sizeof(parameters), parameters.data());
                vkCmdDispatch(command_buffer, static_cast<std::uint32_t>(count), 1, 1);
                VkBufferMemoryBarrier output_barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
                output_barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                output_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                output_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                output_barrier.buffer = output.handle;
                output_barrier.offset = base_row * sizeof(float);
                output_barrier.size = count * sizeof(float);
                vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                     0, 0, nullptr, 1, &output_barrier, 0, nullptr);
                submit_commands();
            }
            std::memcpy(result.data(), output.mapped, output_bytes);
            return result;
        } catch (...) {
            return std::nullopt;
        }
    }
};

VulkanBackend::VulkanBackend(std::size_t weight_cache_budget_bytes)
    : impl_(std::make_unique<Impl>(weight_cache_budget_bytes)) {}
VulkanBackend::~VulkanBackend() = default;
const std::string& VulkanBackend::device_name() const noexcept { return impl_->name; }
std::size_t VulkanBackend::device_local_memory_bytes() const noexcept { return impl_->local_memory; }
std::size_t VulkanBackend::weight_cache_budget_bytes() const noexcept { return impl_->effective_weight_budget; }
std::size_t VulkanBackend::cached_weight_bytes() const noexcept { return impl_->resident_weight_bytes; }

std::optional<std::vector<float>> VulkanBackend::try_matvec(const TensorInfo& tensor,
                                                            std::span<const std::byte> weights,
                                                            std::span<const float> input) {
    return impl_->matvec(tensor, weights, input);
}

} // namespace ynix_ai_engine
