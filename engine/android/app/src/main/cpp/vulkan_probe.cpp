#include <jni.h>
#include <vulkan/vulkan.h>
#include <sstream>
#include <string>
#include <vector>
#include <cstring>
#include <cstdint>
#include <chrono>
#include <algorithm>
#include "vector_shader_spv.h"

static std::string resultName(VkResult r) { return std::to_string(static_cast<int>(r)); }

static void reportVulkanMemory(VkPhysicalDevice physical, std::ostream& out) {
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(physical, &mp);
    out << "Vulkan memory heaps: " << mp.memoryHeapCount << "\n";
    for (uint32_t i = 0; i < mp.memoryHeapCount; ++i) {
        const auto& h = mp.memoryHeaps[i];
        out << "Heap " << i << ": " << (h.size / (1024 * 1024)) << " MiB, flags=" << h.flags << "\n";
    }
    out << "Vulkan memory types: " << mp.memoryTypeCount << "\n";
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        const auto& t = mp.memoryTypes[i];
        out << "Type " << i << ": heap=" << t.heapIndex << ", flags=" << t.propertyFlags << "\n";
    }
}

static bool runMemoryAllocationProbe(VkPhysicalDevice physical, VkDevice device, std::ostream& out) {
    constexpr VkDeviceSize testBytes = 1024 * 1024;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bufferInfo.size = testBytes;
    bufferInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(device, &bufferInfo, nullptr, &buffer);
    if (r != VK_SUCCESS) {
        out << "1 MiB GPU buffer creation: FAIL (" << resultName(r) << ")\n";
        return false;
    }
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(device, buffer, &requirements);
    VkPhysicalDeviceMemoryProperties properties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &properties);
    uint32_t typeIndex = UINT32_MAX;
    for (uint32_t i = 0; i < properties.memoryTypeCount; ++i) {
        if ((requirements.memoryTypeBits & (1u << i)) &&
            (properties.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            typeIndex = i;
            break;
        }
    }
    if (typeIndex == UINT32_MAX) {
        out << "1 MiB device-local memory type: NOT AVAILABLE\n";
        vkDestroyBuffer(device, buffer, nullptr);
        return false;
    }
    VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocation.allocationSize = requirements.size;
    allocation.memoryTypeIndex = typeIndex;
    r = vkAllocateMemory(device, &allocation, nullptr, &memory);
    if (r == VK_SUCCESS) r = vkBindBufferMemory(device, buffer, memory, 0);
    const bool passed = (r == VK_SUCCESS);
    out << "1 MiB Vulkan buffer allocation + bind: "
        << (passed ? "PASS" : "FAIL") << " (" << testBytes << " bytes requested)\n";
    if (memory) vkFreeMemory(device, memory, nullptr);
    vkDestroyBuffer(device, buffer, nullptr);
    return passed;
}

static bool runVectorCompute(VkPhysicalDevice physical, VkDevice device, VkQueue queue, uint32_t family, std::ostringstream& out) {
    constexpr uint32_t N = 4096;
    constexpr VkDeviceSize bytes = N * sizeof(uint32_t);
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    bool passed = false;
    void* mapped = nullptr;
    auto cleanup = [&]() {
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (commandPool) vkDestroyCommandPool(device, commandPool, nullptr);
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (shader) vkDestroyShaderModule(device, shader, nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        if (pool) vkDestroyDescriptorPool(device, pool, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
        if (buffer) vkDestroyBuffer(device, buffer, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    };
    VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bi.size = bytes; bi.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vkCreateBuffer(device, &bi, nullptr, &buffer);
    if (r != VK_SUCCESS) { out << "Compute buffer creation: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(device, buffer, &req);
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(physical, &mp);
    uint32_t memoryType = UINT32_MAX;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
        if ((req.memoryTypeBits & (1u << i)) && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { memoryType = i; break; }
    }
    if (memoryType == UINT32_MAX) { out << "Host-visible coherent memory: NOT AVAILABLE\n"; cleanup(); return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; mai.allocationSize = req.size; mai.memoryTypeIndex = memoryType;
    r = vkAllocateMemory(device, &mai, nullptr, &memory);
    if (r != VK_SUCCESS) { out << "Compute memory allocation: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    r = vkBindBufferMemory(device, buffer, memory, 0);
    if (r != VK_SUCCESS) { out << "Compute buffer bind: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    r = vkMapMemory(device, memory, 0, bytes, 0, &mapped);
    if (r != VK_SUCCESS) { out << "Compute buffer map: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    auto* values = static_cast<uint32_t*>(mapped);
    for (uint32_t i = 0; i < N; ++i) values[i] = i;
    vkUnmapMemory(device, memory);

    VkDescriptorSetLayoutBinding binding{}; binding.binding = 0; binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binding.descriptorCount = 1; binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; sli.bindingCount = 1; sli.pBindings = &binding;
    r = vkCreateDescriptorSetLayout(device, &sli, nullptr, &setLayout);
    if (r != VK_SUCCESS) { out << "Compute descriptor layout: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; pci.maxSets = 1; pci.poolSizeCount = 1; pci.pPoolSizes = &ps;
    r = vkCreateDescriptorPool(device, &pci, nullptr, &pool);
    if (r != VK_SUCCESS) { out << "Compute descriptor pool: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool = pool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &setLayout;
    VkDescriptorSet set = VK_NULL_HANDLE; r = vkAllocateDescriptorSets(device, &dsai, &set);
    if (r != VK_SUCCESS) { out << "Compute descriptor set: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkDescriptorBufferInfo dbi{buffer, 0, bytes};
    VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; write.dstSet = set; write.dstBinding = 0; write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &dbi;
    vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &setLayout;
    r = vkCreatePipelineLayout(device, &pli, nullptr, &pipelineLayout);
    if (r != VK_SUCCESS) { out << "Compute pipeline layout: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    std::vector<uint32_t> code((kVectorShaderSpvSize + 3) / 4, 0); std::memcpy(code.data(), kVectorShaderSpv, kVectorShaderSpvSize);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = kVectorShaderSpvSize; smi.pCode = code.data();
    r = vkCreateShaderModule(device, &smi, nullptr, &shader);
    if (r != VK_SUCCESS) { out << "Compute shader module: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = shader; stage.pName = "main";
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpi.stage = stage; cpi.layout = pipelineLayout;
    r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline);
    if (r != VK_SUCCESS) { out << "Compute pipeline creation: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; cpci.queueFamilyIndex = family;
    r = vkCreateCommandPool(device, &cpci, nullptr, &commandPool);
    if (r != VK_SUCCESS) { out << "Compute command pool: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cbai.commandPool = commandPool; cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cbai.commandBufferCount = 1;
    VkCommandBuffer command = VK_NULL_HANDLE; r = vkAllocateCommandBuffers(device, &cbai, &command);
    if (r != VK_SUCCESS) { out << "Compute command buffer: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(command, &begin);
    if (r != VK_SUCCESS) { out << "Compute command begin: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(command, (N + 63) / 64, 1, 1);
    VkBufferMemoryBarrier readbackBarrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    readbackBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    readbackBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    readbackBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readbackBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    readbackBarrier.buffer = buffer;
    readbackBarrier.offset = 0;
    readbackBarrier.size = bytes;
    vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &readbackBarrier, 0, nullptr);
    r = vkEndCommandBuffer(command);
    if (r != VK_SUCCESS) { out << "Compute command end: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; r = vkCreateFence(device, &fci, nullptr, &fence);
    if (r != VK_SUCCESS) { out << "Compute fence: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount = 1; submit.pCommandBuffers = &command;
    const auto gpuStart = std::chrono::steady_clock::now();
    r = vkQueueSubmit(queue, 1, &submit, fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL);
    const auto gpuEnd = std::chrono::steady_clock::now();
    const double elapsedMs = std::chrono::duration<double, std::milli>(gpuEnd - gpuStart).count();
    out << "GPU dispatch + completion (CPU-measured): " << elapsedMs << " ms\n";
    if (r != VK_SUCCESS) { out << "GPU compute execution: FAIL/TIMEOUT (" << resultName(r) << ")\n"; cleanup(); return false; }
    r = vkMapMemory(device, memory, 0, bytes, 0, &mapped);
    if (r != VK_SUCCESS) { out << "GPU result readback: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    values = static_cast<uint32_t*>(mapped);
    passed = true;
    for (uint32_t i = 0; i < N; ++i) if (values[i] != i * 3u + 7u) { passed = false; break; }
    vkUnmapMemory(device, memory);
    out << "GPU shader dispatch: " << (passed ? "PASS" : "FAIL") << " (4096 work items)\n";
    out << "GPU-to-CPU result verification: " << (passed ? "PASS" : "FAIL") << "\n";
    cleanup();
    return passed;
}


static bool runBufferTransferProbe(VkPhysicalDevice physical, VkDevice device, VkQueue queue, uint32_t family, std::ostream& out) {
    constexpr uint32_t N = 1024;
    constexpr VkDeviceSize bytes = N * sizeof(uint32_t);
    VkBuffer src = VK_NULL_HANDLE, dst = VK_NULL_HANDLE;
    VkDeviceMemory srcMem = VK_NULL_HANDLE, dstMem = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE; VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE; VkShaderModule shader = VK_NULL_HANDLE; VkPipeline pipeline = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    void* srcMap = nullptr; void* dstMap = nullptr;
    bool ok = false;
    auto cleanup = [&]() {
        if (srcMap) vkUnmapMemory(device, srcMem);
        if (dstMap) vkUnmapMemory(device, dstMem);
        if (fence) vkDestroyFence(device, fence, nullptr);
        if (pool) vkDestroyCommandPool(device, pool, nullptr);
        if (pipeline) vkDestroyPipeline(device, pipeline, nullptr);
        if (shader) vkDestroyShaderModule(device, shader, nullptr);
        if (pipelineLayout) vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        if (descriptorPool) vkDestroyDescriptorPool(device, descriptorPool, nullptr);
        if (setLayout) vkDestroyDescriptorSetLayout(device, setLayout, nullptr);
        if (src) vkDestroyBuffer(device, src, nullptr);
        if (dst) vkDestroyBuffer(device, dst, nullptr);
        if (srcMem) vkFreeMemory(device, srcMem, nullptr);
        if (dstMem) vkFreeMemory(device, dstMem, nullptr);
    };
    VkPhysicalDeviceMemoryProperties mp{}; vkGetPhysicalDeviceMemoryProperties(physical, &mp);
    auto makeBuffer = [&](VkBufferUsageFlags usage, VkBuffer& buffer, VkDeviceMemory& memory) -> bool {
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO}; bi.size = bytes; bi.usage = usage; bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        VkResult r = vkCreateBuffer(device, &bi, nullptr, &buffer); if (r != VK_SUCCESS) return false;
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(device, buffer, &req);
        uint32_t type = UINT32_MAX;
        for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
            VkMemoryPropertyFlags f = mp.memoryTypes[i].propertyFlags;
            if ((req.memoryTypeBits & (1u << i)) && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { type = i; break; }
        }
        if (type == UINT32_MAX) return false;
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO}; ai.allocationSize = req.size; ai.memoryTypeIndex = type;
        r = vkAllocateMemory(device, &ai, nullptr, &memory); if (r != VK_SUCCESS) return false;
        return vkBindBufferMemory(device, buffer, memory, 0) == VK_SUCCESS;
    };
    if (!makeBuffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, src, srcMem) || !makeBuffer(VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, dst, dstMem)) {
        out << "GPU buffer transfer setup: FAIL\\n"; cleanup(); return false;
    }
    VkResult r = vkMapMemory(device, srcMem, 0, bytes, 0, &srcMap);
    if (r == VK_SUCCESS) r = vkMapMemory(device, dstMem, 0, bytes, 0, &dstMap);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer map: FAIL (" << resultName(r) << ")\\n"; cleanup(); return false; }
    auto* input = static_cast<uint32_t*>(srcMap); auto* output = static_cast<uint32_t*>(dstMap);
    for (uint32_t i = 0; i < N; ++i) { input[i] = (i * 17u) ^ 0x5a5a1234u; output[i] = 0u; }
    vkUnmapMemory(device, srcMem); srcMap = nullptr;
    vkUnmapMemory(device, dstMem); dstMap = nullptr;
    VkDescriptorSetLayoutBinding binding{}; binding.binding = 0; binding.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; binding.descriptorCount = 1; binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    VkDescriptorSetLayoutCreateInfo sli{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO}; sli.bindingCount = 1; sli.pBindings = &binding;
    r = vkCreateDescriptorSetLayout(device, &sli, nullptr, &setLayout);
    if (r != VK_SUCCESS) { out << "Combined pipeline descriptor layout: FAIL\n"; cleanup(); return false; }
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}; VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO}; dpci.maxSets = 1; dpci.poolSizeCount = 1; dpci.pPoolSizes = &ps;
    r = vkCreateDescriptorPool(device, &dpci, nullptr, &descriptorPool);
    if (r != VK_SUCCESS) { out << "Combined pipeline descriptor pool: FAIL\n"; cleanup(); return false; }
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO}; dsai.descriptorPool = descriptorPool; dsai.descriptorSetCount = 1; dsai.pSetLayouts = &setLayout;
    VkDescriptorSet set = VK_NULL_HANDLE; r = vkAllocateDescriptorSets(device, &dsai, &set);
    if (r != VK_SUCCESS) { out << "Combined pipeline descriptor set: FAIL\n"; cleanup(); return false; }
    VkDescriptorBufferInfo dbi{dst, 0, bytes}; VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}; write.dstSet = set; write.dstBinding = 0; write.descriptorCount = 1; write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; write.pBufferInfo = &dbi; vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);
    VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO}; pli.setLayoutCount = 1; pli.pSetLayouts = &setLayout;
    r = vkCreatePipelineLayout(device, &pli, nullptr, &pipelineLayout);
    if (r != VK_SUCCESS) { out << "Combined pipeline layout: FAIL\n"; cleanup(); return false; }
    std::vector<uint32_t> code((kVectorShaderSpvSize + 3) / 4, 0); std::memcpy(code.data(), kVectorShaderSpv, kVectorShaderSpvSize);
    VkShaderModuleCreateInfo smi{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO}; smi.codeSize = kVectorShaderSpvSize; smi.pCode = code.data();
    r = vkCreateShaderModule(device, &smi, nullptr, &shader);
    if (r != VK_SUCCESS) { out << "Combined compute shader module: FAIL\n"; cleanup(); return false; }
    VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO}; stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; stage.module = shader; stage.pName = "main";
    VkComputePipelineCreateInfo cpi{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO}; cpi.stage = stage; cpi.layout = pipelineLayout;
    r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cpi, nullptr, &pipeline);
    if (r != VK_SUCCESS) { out << "Combined compute pipeline: FAIL (" << resultName(r) << ")\n"; cleanup(); return false; }
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pci.queueFamilyIndex = family;
    r = vkCreateCommandPool(device, &pci, nullptr, &pool);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer command pool: FAIL\\n"; cleanup(); return false; }
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO}; cai.commandPool = pool; cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount = 1;
    r = vkAllocateCommandBuffers(device, &cai, &cmd);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer command allocation: FAIL\\n"; cleanup(); return false; }
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(cmd, &begin);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer command begin: FAIL\\n"; cleanup(); return false; }
    VkBufferCopy region{}; region.size = bytes; vkCmdCopyBuffer(cmd, src, dst, 1, &region);
    VkBufferMemoryBarrier toCompute{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER}; toCompute.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT; toCompute.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT; toCompute.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; toCompute.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; toCompute.buffer = dst; toCompute.offset = 0; toCompute.size = bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &toCompute, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline); vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1, &set, 0, nullptr); vkCmdDispatch(cmd, (N + 63) / 64, 1, 1);
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT; barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED; barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = dst; barrier.offset = 0; barrier.size = bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer command end: FAIL\\n"; cleanup(); return false; }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; r = vkCreateFence(device, &fci, nullptr, &fence);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer fence: FAIL\\n"; cleanup(); return false; }
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO}; si.commandBufferCount = 1; si.pCommandBuffers = &cmd;
    r = vkQueueSubmit(queue, 1, &si, fence);
    if (r == VK_SUCCESS) r = vkWaitForFences(device, 1, &fence, VK_TRUE, 5000000000ULL);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer execution: FAIL (" << resultName(r) << ")\\n"; cleanup(); return false; }
    r = vkMapMemory(device, dstMem, 0, bytes, 0, &dstMap);
    if (r != VK_SUCCESS) { out << "GPU buffer transfer readback map: FAIL\\n"; cleanup(); return false; }
    output = static_cast<uint32_t*>(dstMap); ok = true;
    for (uint32_t i = 0; i < N; ++i) if (output[i] != (((i * 17u) ^ 0x5a5a1234u) * 3u + 7u)) { ok = false; break; }
    out << "GPU copy -> compute shader -> readback verification: " << (ok ? "PASS" : "FAIL") << " (" << bytes << " bytes, 1024 values)\\n";
    cleanup(); return ok;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_videostudio_engine_MainActivity_nativeVulkanReport(JNIEnv* env, jobject) {
    std::ostringstream out;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO}; app.pApplicationName = "Video Studio Compute Test"; app.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ici.pApplicationInfo = &app;
    VkInstance instance = VK_NULL_HANDLE; VkResult r = vkCreateInstance(&ici, nullptr, &instance);
    if (r != VK_SUCCESS) { out << "Vulkan instance creation: FAIL (" << resultName(r) << ")"; return env->NewStringUTF(out.str().c_str()); }
    uint32_t count = 0; vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count); if (count) vkEnumeratePhysicalDevices(instance, &count, devices.data());
    out << "Physical Vulkan devices: " << count << "\n";
    bool anyPass = false;
    for (auto physical : devices) {
        VkPhysicalDeviceProperties props{}; vkGetPhysicalDeviceProperties(physical, &props);
        out << "GPU: " << props.deviceName << "\n";
        uint32_t qCount = 0; vkGetPhysicalDeviceQueueFamilyProperties(physical, &qCount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qCount); vkGetPhysicalDeviceQueueFamilyProperties(physical, &qCount, qprops.data());
        uint32_t family = UINT32_MAX;
        for (uint32_t i = 0; i < qCount; ++i) if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qprops[i].queueCount) { family = i; break; }
        if (family == UINT32_MAX) { out << "Compute queue: NOT AVAILABLE\n"; continue; }
        float priority = 1.0f; VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO}; qci.queueFamilyIndex = family; qci.queueCount = 1; qci.pQueuePriorities = &priority;
        VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO}; dci.queueCreateInfoCount = 1; dci.pQueueCreateInfos = &qci;
        VkDevice device = VK_NULL_HANDLE; r = vkCreateDevice(physical, &dci, nullptr, &device);
        if (r != VK_SUCCESS) { out << "Logical device: FAIL (" << resultName(r) << ")\n"; continue; }
        VkQueue queue = VK_NULL_HANDLE; vkGetDeviceQueue(device, family, 0, &queue);
        reportVulkanMemory(physical, out);
        const bool memoryPass = runMemoryAllocationProbe(physical, device, out);
        const bool computePass = runVectorCompute(physical, device, queue, family, out);
        const bool transferPass = runBufferTransferProbe(physical, device, queue, family, out);
        anyPass = (memoryPass && computePass && transferPass) || anyPass;
        vkDeviceWaitIdle(device); vkDestroyDevice(device, nullptr);
    }
    vkDestroyInstance(instance, nullptr);
    out << "\nRESULT: " << (anyPass ? "VULKAN_MEMORY_COMPUTE_PIPELINE_PASS" : "VULKAN_DIAGNOSTIC_TEST_FAILED") << "\n";
    out << "This small test does not establish that a large video diffusion model will fit or run efficiently.\n";
    return env->NewStringUTF(out.str().c_str());
}
