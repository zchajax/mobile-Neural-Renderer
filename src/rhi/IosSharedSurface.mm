#include "rhi/VulkanResources.h"
#include "core/Log.h"

#if defined(MNR_PLATFORM_IOS)

#import <CoreFoundation/CoreFoundation.h>
#import <IOSurface/IOSurface.h>
#include <mach/kern_return.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace mnr::rhi {

bool CreateExternalIosSurfaceBuffer(VulkanContext& ctx, VkDeviceSize byteSize, VkBufferUsageFlags usage,
                                    GpuBuffer& outBuf, void** outIoSurfaceHandle, const char* debugName) {
    outBuf = GpuBuffer{};
    if (!outIoSurfaceHandle) {
        return false;
    }
    *outIoSurfaceHandle = nullptr;
    if (!ctx.GetCaps().supportsExternalMemoryHost || !ctx.GetPfnGetMemoryHostPointerProperties() || byteSize == 0) {
        return false;
    }

    VkPhysicalDeviceExternalMemoryHostPropertiesEXT hostExtProps{};
    hostExtProps.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &hostExtProps;
    vkGetPhysicalDeviceProperties2(ctx.GetPhysicalDevice(), &props2);

    // Apple Silicon uses 16 KB pages; keep row stride 4096 B so kIOSurfaceWidth stays well within
    // iOS hardware IOSurfaceGetPropertyMaximum(kIOSurfaceWidth) (16384) while preserving flat linear layout.
    constexpr VkDeviceSize kRowBytes = 4096ull;
    const VkDeviceSize align = std::max<VkDeviceSize>(
        16384ull, std::max<VkDeviceSize>(kRowBytes, hostExtProps.minImportedHostPointerAlignment));
    const VkDeviceSize alignedBytes = (byteSize + align - 1ull) & ~(align - 1ull);
    if (alignedBytes > 0x7FFFFFFFull || (alignedBytes % kRowBytes) != 0) {
        return false;
    }
    const int64_t rowWidthVal = static_cast<int64_t>(kRowBytes);
    const int64_t rowHeightVal = static_cast<int64_t>(alignedBytes / kRowBytes);
    const int64_t allocSizeVal = static_cast<int64_t>(alignedBytes);
    const int64_t oneVal = 1;

    CFNumberRef cfWidth = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &rowWidthVal);
    CFNumberRef cfHeight = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &rowHeightVal);
    CFNumberRef cfBpe = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &oneVal);
    CFNumberRef cfBpr = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &rowWidthVal);
    CFNumberRef cfAlloc = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt64Type, &allocSizeVal);

    const void* keys[5] = {
        kIOSurfaceWidth, kIOSurfaceHeight, kIOSurfaceBytesPerElement,
        kIOSurfaceBytesPerRow, kIOSurfaceAllocSize
    };
    const void* values[5] = {cfWidth, cfHeight, cfBpe, cfBpr, cfAlloc};
    CFDictionaryRef props = CFDictionaryCreate(
        kCFAllocatorDefault, keys, values, 5,
        &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);

    IOSurfaceRef surface = IOSurfaceCreate(props);
    CFRelease(props);
    CFRelease(cfWidth);
    CFRelease(cfHeight);
    CFRelease(cfBpe);
    CFRelease(cfBpr);
    CFRelease(cfAlloc);

    if (!surface) {
        return false;
    }

    if (IOSurfaceLock(surface, 0, nullptr) != KERN_SUCCESS) {
        CFRelease(surface);
        return false;
    }
    void* basePtr = IOSurfaceGetBaseAddress(surface);
    if (!basePtr || (reinterpret_cast<uintptr_t>(basePtr) % align) != 0 ||
        IOSurfaceGetAllocSize(surface) < static_cast<size_t>(alignedBytes)) {
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }
    std::memset(basePtr, 0, static_cast<size_t>(alignedBytes));

    VkDevice dev = ctx.GetDevice();
    VkMemoryHostPointerPropertiesEXT ptrProps{};
    ptrProps.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
    if (ctx.GetPfnGetMemoryHostPointerProperties()(
            dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, basePtr, &ptrProps) != VK_SUCCESS ||
        ptrProps.memoryTypeBits == 0) {
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }

    VkExternalMemoryBufferCreateInfo extBufInfo{};
    extBufInfo.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    extBufInfo.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.pNext = &extBufInfo;
    bci.size = alignedBytes;
    bci.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer vkBuf = VK_NULL_HANDLE;
    if (vkCreateBuffer(dev, &bci, nullptr, &vkBuf) != VK_SUCCESS) {
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }

    VkMemoryRequirements memReqs{};
    vkGetBufferMemoryRequirements(dev, vkBuf, &memReqs);
    const uint32_t validBits = memReqs.memoryTypeBits & ptrProps.memoryTypeBits;
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(ctx.GetPhysicalDevice(), &memProps);

    uint32_t chosenType = UINT32_MAX;
    for (uint32_t t = 0; t < memProps.memoryTypeCount; ++t) {
        if ((validBits & (1u << t)) != 0) {
            chosenType = t;
            break;
        }
    }
    if (chosenType == UINT32_MAX || alignedBytes < memReqs.size) {
        vkDestroyBuffer(dev, vkBuf, nullptr);
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }

    VkImportMemoryHostPointerInfoEXT importHost{};
    importHost.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
    importHost.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    importHost.pHostPointer = basePtr;

    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.pNext = &importHost;
    allocInfo.allocationSize = alignedBytes;
    allocInfo.memoryTypeIndex = chosenType;

    VkDeviceMemory devMem = VK_NULL_HANDLE;
    if (vkAllocateMemory(dev, &allocInfo, nullptr, &devMem) != VK_SUCCESS) {
        vkDestroyBuffer(dev, vkBuf, nullptr);
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }

    if (vkBindBufferMemory(dev, vkBuf, devMem, 0) != VK_SUCCESS) {
        vkDestroyBuffer(dev, vkBuf, nullptr);
        vkFreeMemory(dev, devMem, nullptr);
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        return false;
    }

    outBuf.handle = vkBuf;
    outBuf.allocation = VK_NULL_HANDLE;
    outBuf.externalMemory = devMem;
    outBuf.size = alignedBytes;
    outBuf.mapped = basePtr;
    outBuf.usesForeignQueue = false; // VK_EXT_external_memory_host uses HOST_BIT barriers, not FOREIGN queue family
    if (debugName) {
        ctx.SetObjectName(VK_OBJECT_TYPE_BUFFER, reinterpret_cast<uint64_t>(vkBuf), debugName);
    }
    *outIoSurfaceHandle = surface;
    return true;
}

void ReleaseExternalIosSurfaceHandle(void*& ioSurfaceHandle) {
    if (ioSurfaceHandle) {
        IOSurfaceRef surface = static_cast<IOSurfaceRef>(ioSurfaceHandle);
        IOSurfaceUnlock(surface, 0, nullptr);
        CFRelease(surface);
        ioSurfaceHandle = nullptr;
    }
}

} // namespace mnr::rhi

#endif // MNR_PLATFORM_IOS
