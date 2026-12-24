#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// C ABI bridge invoked by iOS Objective-C++ host (ios/MNRViewController.mm)
void* mnr_ios_create(void* caMetalLayer, uint32_t width, uint32_t height,
                     const char* bundleResourceDir, const char* documentsDir);
void mnr_ios_resize(void* handle, uint32_t width, uint32_t height);
void mnr_ios_render_frame(void* handle);
void mnr_ios_touch_orbit(void* handle, float deltaYawDeg, float deltaPitchDeg);
void mnr_ios_touch_zoom(void* handle, float deltaZoom);
void mnr_ios_destroy(void* handle);

#ifdef __cplusplus
}
#endif
