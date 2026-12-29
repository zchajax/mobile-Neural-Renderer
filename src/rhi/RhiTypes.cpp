#include "rhi/RhiTypes.h"
#include "rhi/Rhi.h"
#include "core/Log.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>

#if defined(MNR_ENABLE_VULKAN) || !defined(MNR_PLATFORM_IOS)
#include "rhi/VulkanRhi.h"
#endif
#if defined(MNR_ENABLE_METAL)
#include "rhi/MetalRhi.h"
#endif

namespace mnr::rhi {

bool GetFormatBlockMetrics(Format fmt, uint32_t& outBlockW, uint32_t& outBlockH, uint32_t& outBytesPerBlock) {
    switch (fmt) {
        case Format::BC1_Unorm:
        case Format::BC1_Srgb:
        case Format::ETC2_RGB8_Unorm:
        case Format::ETC2_RGB8_Srgb:
            outBlockW = 4u; outBlockH = 4u; outBytesPerBlock = 8u;
            return true;
        case Format::BC3_Unorm:
        case Format::BC3_Srgb:
        case Format::BC5_Unorm:
        case Format::BC7_Unorm:
        case Format::BC7_Srgb:
        case Format::ETC2_RGBA8_Unorm:
        case Format::ETC2_RGBA8_Srgb:
        case Format::EAC_RG11_Unorm:
        case Format::ASTC_4x4_Unorm:
        case Format::ASTC_4x4_Srgb:
            outBlockW = 4u; outBlockH = 4u; outBytesPerBlock = 16u;
            return true;
        case Format::ASTC_6x6_Unorm:
        case Format::ASTC_6x6_Srgb:
            outBlockW = 6u; outBlockH = 6u; outBytesPerBlock = 16u;
            return true;
        case Format::ASTC_8x8_Unorm:
        case Format::ASTC_8x8_Srgb:
            outBlockW = 8u; outBlockH = 8u; outBytesPerBlock = 16u;
            return true;
        default:
            outBlockW = 0u; outBlockH = 0u; outBytesPerBlock = 0u;
            return false;
    }
}

bool ValidateCompressedTexture2DArrayUpload(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                            uint32_t width, uint32_t height, Format fmt,
                                            uint64_t alignment, uint64_t& outTotalAlignedBytes,
                                            std::string* outError) {
    outTotalAlignedBytes = 0u;
    auto fail = [&](const std::string& msg) -> bool {
        if (outError) *outError = msg;
        return false;
    };

    uint32_t bw = 0u, bh = 0u, bpb = 0u;
    if (!IsCompressedFormat(fmt) || !GetFormatBlockMetrics(fmt, bw, bh, bpb)) {
        return fail("Format is not a supported block-compressed format");
    }
    if (width == 0u || height == 0u) {
        return fail("Base texture dimensions must be non-zero");
    }
    if (layerMips.empty() || layerMips[0].empty()) {
        return fail("Compressed upload has empty layer or mip list");
    }

    const uint64_t align = std::max<uint64_t>(alignment, 1u);
    if ((align & (align - 1u)) != 0u) {
        return fail("Upload alignment must be a power of two");
    }

    const uint32_t maxPossibleMips =
        static_cast<uint32_t>(std::floor(std::log2(static_cast<double>(std::max(width, height))))) + 1u;
    if (layerMips[0].size() > static_cast<size_t>(maxPossibleMips)) {
        return fail("Mip count exceeds full mip chain for base dimensions");
    }
    const uint32_t mipLevels = static_cast<uint32_t>(layerMips[0].size());

    uint64_t totalBytes = 0u;
    const uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    for (size_t l = 0; l < layerMips.size(); ++l) {
        if (layerMips[l].size() != mipLevels) {
            return fail("Inconsistent mip chain count across array layers");
        }
        for (uint32_t m = 0; m < mipLevels; ++m) {
            const auto& u = layerMips[l][m];
            const uint32_t expW = std::max(1u, width >> m);
            const uint32_t expH = std::max(1u, height >> m);
            if (u.width != expW || u.height != expH) {
                return fail("Compressed mip dimensions do not match expected mip chain");
            }
            if (!u.bytes || u.byteSize == 0u) {
                return fail("Compressed mip upload has null data or zero byte size");
            }
            const uint64_t blocksX = (static_cast<uint64_t>(expW) + bw - 1u) / bw;
            const uint64_t blocksY = (static_cast<uint64_t>(expH) + bh - 1u) / bh;
            if (blocksX > kMaxU64 / std::max<uint64_t>(blocksY, 1u)) {
                return fail("Compressed mip block count overflow");
            }
            const uint64_t blockCount = blocksX * blocksY;
            if (blockCount > kMaxU64 / bpb) {
                return fail("Compressed mip byte size overflow");
            }
            const uint64_t expectedBytes = blockCount * bpb;
            if (static_cast<uint64_t>(u.byteSize) != expectedBytes) {
                return fail("Compressed mip byteSize does not match block format footprint");
            }
            if (totalBytes > kMaxU64 - (align - 1u)) {
                return fail("Total compressed upload alignment overflow");
            }
            const uint64_t alignedOff = (totalBytes + (align - 1u)) & ~(align - 1u);
            if (alignedOff > kMaxU64 - expectedBytes) {
                return fail("Total compressed upload cumulative size overflow");
            }
            totalBytes = alignedOff + expectedBytes;
        }
    }

    if (totalBytes == 0u) {
        return fail("Total compressed upload byte size is zero");
    }
    outTotalAlignedBytes = totalBytes;
    return true;
}

std::string HardwareCapabilities::ToJson() const {
    auto jsonEscape = [](const std::string& in) -> std::string {
        std::string out;
        out.reserve(in.size() + 8u);
        for (unsigned char c : in) {
            if (c == '"') out += "\\\"";
            else if (c == '\\') out += "\\\\";
            else if (c == '\n') out += "\\n";
            else if (c == '\r') out += "\\r";
            else if (c == '\t') out += "\\t";
            else if (c >= 0x20u) out.push_back(static_cast<char>(c));
        }
        return out;
    };
    const uint32_t major = (apiVersion >> 22) & 0x7Fu;
    const uint32_t minor = (apiVersion >> 12) & 0x3FFu;
    const uint32_t patch = apiVersion & 0xFFFu;
    std::ostringstream oss;
    oss << "{\n"
        << "  \"backend\": \"" << BackendTypeName(backend) << "\",\n"
        << "  \"deviceName\": \"" << jsonEscape(deviceName) << "\",\n"
        << "  \"vendorName\": \"" << jsonEscape(vendorName) << "\",\n"
        << "  \"vendorId\": " << vendorId << ",\n"
        << "  \"deviceId\": " << deviceId << ",\n"
        << "  \"apiVersion\": \"" << major << "." << minor << "." << patch << "\",\n";
    if (backend == BackendType::Vulkan) {
        oss << "  \"vulkanApi\": \"" << major << "." << minor << "." << patch << "\",\n";
    } else {
        oss << "  \"metalApi\": \"" << major << "." << minor << "." << patch << "\",\n";
    }
    oss << "  \"isMobileTileBased\": " << (isMobileTileBased ? "true" : "false") << ",\n"
        << "  \"supportsPortabilitySubset\": " << (supportsPortabilitySubset ? "true" : "false") << ",\n"
        << "  \"supportsFloat16\": " << (supportsFloat16 ? "true" : "false") << ",\n"
        << "  \"supportsInt8\": " << (supportsInt8 ? "true" : "false") << ",\n"
        << "  \"supportsStorage16Bit\": " << (supportsStorage16Bit ? "true" : "false") << ",\n"
        << "  \"supportsStorage8Bit\": " << (supportsStorage8Bit ? "true" : "false") << ",\n"
        << "  \"supportsSubgroupArithmetic\": " << (supportsSubgroupArithmetic ? "true" : "false") << ",\n"
        << "  \"supportsSubgroupShuffle\": " << (supportsSubgroupShuffle ? "true" : "false") << ",\n"
        << "  \"supportsCooperativeMatrix\": " << (supportsCooperativeMatrix ? "true" : "false") << ",\n"
        << "  \"supportsCooperativeVector\": " << (supportsCooperativeVector ? "true" : "false") << ",\n"
        << "  \"supportsArmTensors\": " << (supportsArmTensors ? "true" : "false") << ",\n"
        << "  \"supportsArmDataGraph\": " << (supportsArmDataGraph ? "true" : "false") << ",\n"
        << "  \"supportsAndroidHardwareBuffer\": " << (supportsAndroidHardwareBuffer ? "true" : "false") << ",\n"
        << "  \"supportsExternalMemoryForeign\": " << (supportsExternalMemoryForeign ? "true" : "false") << ",\n"
        << "  \"supportsExternalMemoryHost\": " << (supportsExternalMemoryHost ? "true" : "false") << ",\n"
        << "  \"supportsAstcLdr\": " << (supportsAstcLdr ? "true" : "false") << ",\n"
        << "  \"supportsEtc2\": " << (supportsEtc2 ? "true" : "false") << ",\n"
        << "  \"supportsBc\": " << (supportsBc ? "true" : "false") << ",\n"
        << "  \"supportsMetalFX\": " << (supportsMetalFX ? "true" : "false") << ",\n"
        << "  \"subgroupSize\": " << subgroupSize << ",\n"
        << "  \"maxComputeSharedMemorySize\": " << maxComputeSharedMemorySize << ",\n"
        << "  \"maxComputeWorkGroupInvocations\": " << maxComputeWorkGroupInvocations << ",\n"
        << "  \"timestampPeriodNs\": " << timestampPeriodNs << "\n"
        << "}\n";
    return oss.str();
}

void HardwareCapabilities::LogSummary() const {
    const uint32_t major = (apiVersion >> 22) & 0x7Fu;
    const uint32_t minor = (apiVersion >> 12) & 0x3FFu;
    const uint32_t patch = apiVersion & 0xFFFu;
    MNR_LOG_INFO("================ GPU & Neural Capability Report ================");
    MNR_LOG_INFO("RHI Backend       : %s", backend == BackendType::Metal ? "Apple Metal (Native)" : "Vulkan 1.1");
    MNR_LOG_INFO("GPU Device        : %s [%s] (TBDR=%s)",
                 deviceName.c_str(), vendorName.c_str(), isMobileTileBased ? "YES" : "NO");
    MNR_LOG_INFO("Graphics API      : %u.%u.%u | SubgroupSize=%u | SharedMem=%u B",
                 major, minor, patch, subgroupSize, maxComputeSharedMemorySize);
    MNR_LOG_INFO("Neural / ML Exts  : FP16=%d INT8=%d 16BitStorage=%d SubgroupArith=%d",
                 supportsFloat16, supportsInt8, supportsStorage16Bit, supportsSubgroupArithmetic);
    MNR_LOG_INFO("Advanced ML Exts  : CoopMatrix=%d CoopVector=%d ARM_Tensors=%d ARM_DataGraph=%d MetalFX=%d",
                 supportsCooperativeMatrix, supportsCooperativeVector, supportsArmTensors, supportsArmDataGraph,
                 supportsMetalFX);
    MNR_LOG_INFO("Zero-Copy Interop : AHB=%d ForeignQueue=%d HostExtMem=%d | ASTC=%d ETC2=%d BC=%d",
                 supportsAndroidHardwareBuffer, supportsExternalMemoryForeign, supportsExternalMemoryHost,
                 supportsAstcLdr, supportsEtc2, supportsBc);
    MNR_LOG_INFO("================================================================");
}

std::unique_ptr<IRhiDevice> CreateDevice(BackendType backend) {
    if (backend == BackendType::Metal) {
#if defined(MNR_ENABLE_METAL)
        return CreateMetalRhiDevice();
#else
        MNR_LOG_ERROR("Metal RHI backend requested on non-Metal build!");
        return nullptr;
#endif
    }
#if defined(MNR_ENABLE_VULKAN) || !defined(MNR_PLATFORM_IOS)
    return CreateVulkanRhiDevice();
#else
    MNR_LOG_ERROR("Vulkan RHI backend is disabled in this build!");
    return nullptr;
#endif
}

} // namespace mnr::rhi
