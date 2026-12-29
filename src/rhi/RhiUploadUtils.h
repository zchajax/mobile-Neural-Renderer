#pragma once

#include "rhi/RhiTypes.h"

#include <cstdint>
#include <vector>

namespace mnr::rhi {

// ============================================================================
// High-Level Texture Upload, Compressed Array & Readback Utilities
// (Separated from core IRhiDevice to keep device creation/lifecycle lean)
// ============================================================================
class IRhiUploadUtils {
public:
    virtual ~IRhiUploadUtils() = default;

    virtual TextureHandle CreateTexture2DFromRGBA8(const uint8_t* pixels, uint32_t width, uint32_t height,
                                                   bool srgb = true, const char* debugName = nullptr) = 0;
    virtual TextureHandle CreateTexture2DArrayFromRGBA8(const std::vector<const uint8_t*>& layerPixels,
                                                        uint32_t width, uint32_t height, bool srgb = true,
                                                        const char* debugName = nullptr) = 0;
    virtual TextureHandle CreateTexture2DArrayCompressed(const std::vector<std::vector<MipLevelUpload>>& layerMips,
                                                         uint32_t width, uint32_t height, Format fmt,
                                                         const char* debugName = nullptr) = 0;
    virtual void UploadTexture2DRGBA16F(TextureHandle dst, const float* rgbaFloats) = 0;
    virtual void UploadTexture2DRGBA8(TextureHandle dst, const uint8_t* rgbaBytes) = 0;
    virtual bool ReadbackTextureRaw(TextureHandle tex, uint32_t bytesPerPixel, std::vector<uint8_t>& outBytes) = 0;
};

} // namespace mnr::rhi
