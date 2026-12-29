#pragma once

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

// C ABI bridge invoked by iOS Objective-C++ host (ios/MNRViewController.mm)
// Touch action codes: 0 = Began, 1 = Moved, 2 = Ended/Cancelled
void* mnr_ios_create(void* caMetalLayer, uint32_t width, uint32_t height,
                     const char* bundleResourceDir, const char* documentsDir);
const char* mnr_ios_get_last_init_error(void);
void mnr_ios_resize(void* handle, uint32_t width, uint32_t height);
void mnr_ios_render_frame(void* handle);
void mnr_ios_set_paused(void* handle, int paused);
int  mnr_ios_get_target_fps(void* handle);
void mnr_ios_touch_event(void* handle, uint64_t pointerId, int action, float xPx, float yPx);
void mnr_ios_destroy(void* handle);

#ifdef __cplusplus
}
#endif
