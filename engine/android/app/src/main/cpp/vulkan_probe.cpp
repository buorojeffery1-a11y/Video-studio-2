#include <jni.h>
#include <vulkan/vulkan.h>
#include <sstream>
#include <string>
#include <vector>

static std::string resultName(VkResult result) {
    return std::to_string(static_cast<int>(result));
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_videostudio_engine_MainActivity_nativeVulkanReport(JNIEnv* env, jobject) {
    std::ostringstream out;
    out << "NATIVE VULKAN DRIVER PROBE\n";
    VkApplicationInfo appInfo{};
    appInfo.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    appInfo.pApplicationName = "Video Studio Hardware Check";
    appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.pEngineName = "Video Studio";
    appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_0;
    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo = &appInfo;
    VkInstance instance = VK_NULL_HANDLE;
    VkResult status = vkCreateInstance(&instanceInfo, nullptr, &instance);
    if (status != VK_SUCCESS) {
        out << "Vulkan instance creation: FAILED (VkResult " << resultName(status) << ")\n";
        return env->NewStringUTF(out.str().c_str());
    }

    uint32_t physicalCount = 0;
    status = vkEnumeratePhysicalDevices(instance, &physicalCount, nullptr);
    if (status != VK_SUCCESS || physicalCount == 0) {
        out << "Physical Vulkan devices: none (VkResult " << resultName(status) << ")\n";
        vkDestroyInstance(instance, nullptr);
        return env->NewStringUTF(out.str().c_str());
    }
    std::vector<VkPhysicalDevice> devices(physicalCount);
    status = vkEnumeratePhysicalDevices(instance, &physicalCount, devices.data());
    if (status != VK_SUCCESS) {
        out << "Physical-device enumeration failed (VkResult " << resultName(status) << ")\n";
        vkDestroyInstance(instance, nullptr);
        return env->NewStringUTF(out.str().c_str());
    }

    out << "Physical Vulkan devices: " << physicalCount << "\n";
    for (uint32_t i = 0; i < physicalCount; ++i) {
        VkPhysicalDevice physical = devices[i];
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceProperties(physical, &props);
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        out << "\nDEVICE " << (i + 1) << "\n";
        out << "Name: " << props.deviceName << "\n";
        out << "Vendor ID: 0x" << std::hex << props.vendorID << std::dec << "\n";
        out << "Vulkan API: " << VK_VERSION_MAJOR(props.apiVersion) << "."
            << VK_VERSION_MINOR(props.apiVersion) << "." << VK_VERSION_PATCH(props.apiVersion) << "\n";
        out << "Max image dimension: " << props.limits.maxImageDimension2D << "\n";
        out << "Max compute workgroup invocations: " << props.limits.maxComputeWorkGroupInvocations << "\n";
        out << "Max compute workgroup size: " << props.limits.maxComputeWorkGroupSize[0] << " x "
            << props.limits.maxComputeWorkGroupSize[1] << " x " << props.limits.maxComputeWorkGroupSize[2] << "\n";
        out << "Max storage buffer range: " << props.limits.maxStorageBufferRange << " bytes\n";
        uint64_t localBytes = 0;
        for (uint32_t h = 0; h < memory.memoryHeapCount; ++h) {
            if ((memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0)
                localBytes += memory.memoryHeaps[h].size;
        }
        out << "Device-local heaps reported: " << (localBytes / (1024 * 1024)) << " MB\n";

        uint32_t queueCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &queueCount, nullptr);
        std::vector<VkQueueFamilyProperties> queues(queueCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &queueCount, queues.data());
        int32_t computeFamily = -1;
        int32_t dedicatedFamily = -1;
        for (uint32_t q = 0; q < queueCount; ++q) {
            VkQueueFlags flags = queues[q].queueFlags;
            if ((flags & VK_QUEUE_COMPUTE_BIT) && queues[q].queueCount > 0) {
                if (computeFamily < 0) computeFamily = static_cast<int32_t>(q);
                if ((flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    dedicatedFamily = static_cast<int32_t>(q);
                    break;
                }
            }
        }
        if (dedicatedFamily >= 0) computeFamily = dedicatedFamily;
        if (computeFamily < 0) {
            out << "Compute queue: NOT AVAILABLE\n";
            continue;
        }
        out << "Compute queue family: " << computeFamily
            << (dedicatedFamily >= 0 ? " (dedicated)" : " (shared with graphics)") << "\n";

        float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{};
        queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queueInfo.queueFamilyIndex = static_cast<uint32_t>(computeFamily);
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        VkDeviceCreateInfo deviceInfo{};
        deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        VkDevice logicalDevice = VK_NULL_HANDLE;
        VkResult deviceStatus = vkCreateDevice(physical, &deviceInfo, nullptr, &logicalDevice);
        if (deviceStatus != VK_SUCCESS) {
            out << "Logical device creation: FAILED (VkResult " << resultName(deviceStatus) << ")\n";
            continue;
        }
        VkQueue computeQueue = VK_NULL_HANDLE;
        vkGetDeviceQueue(logicalDevice, static_cast<uint32_t>(computeFamily), 0, &computeQueue);
        out << "Logical device creation: SUCCESS\n";
        out << "Compute queue handle: " << (computeQueue ? "available" : "null") << "\n";
        out << "Compute queue setup: " << (computeQueue ? "PASS" : "FAIL") << "\n";
        vkDeviceWaitIdle(logicalDevice);
        vkDestroyDevice(logicalDevice, nullptr);
    }
    out << "\nLIMITATION\n";
    out << "This confirms Vulkan device and compute-queue initialisation only. It does NOT prove that Wan 2.1, a diffusion shader, or a full video-generation workload will fit or run on this phone.\n";
    vkDestroyInstance(instance, nullptr);
    return env->NewStringUTF(out.str().c_str());
}
