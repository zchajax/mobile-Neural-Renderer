#include "platform/ios_bridge.h"
#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <algorithm>

namespace {
struct IosHostState {
    mnr::RendererApp app;
    uint32_t width = 1920;
    uint32_t height = 1080;
    bool paused = false;

    uint64_t uiPointerId = 0;
    uint64_t joyPointerId = 0;
    glm::vec2 joyOrigin{0.0f};
    float joyRadius = 110.0f;

    uint64_t lookPointerId = 0;
    glm::vec2 lookLast{0.0f};
};
} // namespace

extern "C" {

void* mnr_ios_create(void* caMetalLayer, uint32_t width, uint32_t height,
                     const char* bundleResourceDir, const char* documentsDir) {
    if (bundleResourceDir) mnr::FileSystem::SetBaseDir(bundleResourceDir);
    if (documentsDir) mnr::FileSystem::SetWritableDir(documentsDir);

    auto* st = new IosHostState();
    st->width = width;
    st->height = height;

    mnr::AppConfig cfg{};
    cfg.width = width;
    cfg.height = height;
    cfg.isMobileUi = true;
    cfg.extraInstanceExtensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_EXT_METAL_SURFACE_EXTENSION_NAME
    };
    cfg.createSurfaceFn = [caMetalLayer](VkInstance inst) -> VkSurfaceKHR {
#if defined(VK_USE_PLATFORM_METAL_EXT)
        auto pfnCreateMetalSurface = reinterpret_cast<PFN_vkCreateMetalSurfaceEXT>(
            vkGetInstanceProcAddr(inst, "vkCreateMetalSurfaceEXT"));
        if (!pfnCreateMetalSurface) return VK_NULL_HANDLE;
        VkMetalSurfaceCreateInfoEXT ci{};
        ci.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
        ci.pLayer = caMetalLayer;
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        if (pfnCreateMetalSurface(inst, &ci, nullptr, &surf) != VK_SUCCESS) return VK_NULL_HANDLE;
        return surf;
#else
        (void)inst; (void)caMetalLayer;
        return VK_NULL_HANDLE;
#endif
    };

    if (!st->app.Initialize(cfg)) {
        delete st;
        return nullptr;
    }
    return st;
}

void mnr_ios_resize(void* handle, uint32_t width, uint32_t height) {
    if (!handle || width == 0 || height == 0) return;
    auto* st = static_cast<IosHostState*>(handle);
    st->width = width;
    st->height = height;
    st->app.OnWindowResized(width, height);
}

void mnr_ios_set_paused(void* handle, int paused) {
    if (!handle) return;
    auto* st = static_cast<IosHostState*>(handle);
    const bool nextPaused = (paused != 0);
    if (nextPaused == st->paused) return;
    st->paused = nextPaused;
    if (nextPaused) {
        st->uiPointerId = 0;
        st->joyPointerId = 0;
        st->lookPointerId = 0;
        st->app.SetVirtualJoystick(false, st->joyOrigin, st->joyOrigin, st->joyRadius, {0.0f, 0.0f});
        st->app.WaitIdle();
    }
}

void mnr_ios_render_frame(void* handle) {
    if (!handle) return;
    auto* st = static_cast<IosHostState*>(handle);
    if (st->paused) return;
    st->app.RenderFrame();
}

int mnr_ios_get_target_fps(void* handle) {
    if (!handle) return 0;
    return static_cast<IosHostState*>(handle)->app.GetSettings().targetFpsCap;
}

void mnr_ios_touch_event(void* handle, uint64_t pointerId, int action, float xPx, float yPx) {
    if (!handle || pointerId == 0) return;
    auto* st = static_cast<IosHostState*>(handle);
    if (st->paused) return;
    const float splitX = static_cast<float>(st->width) * 0.45f;
    st->joyRadius = std::clamp(static_cast<float>(st->height) * 0.11f, 70.0f, 160.0f);

    // Forward primary pointer to ImGui first; check cached UI window rects so the very first
    // touch-down on HUD widgets immediately captures input without leaking a frame into camera look.
    if (st->uiPointerId == 0 && action == 0) {
        st->app.GetUi().InjectTouchPointer(xPx, yPx, true);
        if (st->app.GetUi().WantCaptureMouse() || st->app.GetUi().IsPointOverUi(xPx, yPx)) {
            st->uiPointerId = pointerId;
            return;
        }
    } else if (st->uiPointerId == pointerId) {
        st->app.GetUi().InjectTouchPointer(xPx, yPx, action != 2);
        if (action == 2) st->uiPointerId = 0;
        return;
    }

    // Non-UI multi-touch: Left half = Virtual Joystick, Right half = Look rotation
    if (action == 0) { // Began
        if (xPx < splitX && st->joyPointerId == 0 &&
            st->app.GetSettings().cameraMode == mnr::CameraMode::UEFreeFly) {
            st->joyPointerId = pointerId;
            st->joyOrigin = {xPx, yPx};
            st->app.SetVirtualJoystick(true, st->joyOrigin, st->joyOrigin, st->joyRadius, {0.0f, 0.0f});
        } else if (st->lookPointerId == 0) {
            st->lookPointerId = pointerId;
            st->lookLast = {xPx, yPx};
        }
    } else if (action == 1) { // Moved
        if (pointerId == st->joyPointerId) {
            glm::vec2 delta = glm::vec2(xPx, yPx) - st->joyOrigin;
            float len = glm::length(delta);
            if (len > st->joyRadius) delta *= (st->joyRadius / len);
            glm::vec2 knob = st->joyOrigin + delta;
            glm::vec2 axis(delta.x / st->joyRadius, -delta.y / st->joyRadius);
            st->app.SetVirtualJoystick(true, st->joyOrigin, knob, st->joyRadius, axis);
        } else if (pointerId == st->lookPointerId) {
            float dx = xPx - st->lookLast.x;
            float dy = yPx - st->lookLast.y;
            st->lookLast = {xPx, yPx};
            st->app.HandleMobileLookDrag(dx, dy);
        }
    } else { // Ended / Cancelled
        if (pointerId == st->joyPointerId) {
            st->joyPointerId = 0;
            st->app.SetVirtualJoystick(false, st->joyOrigin, st->joyOrigin, st->joyRadius, {0.0f, 0.0f});
        }
        if (pointerId == st->lookPointerId) {
            st->lookPointerId = 0;
        }
        st->app.GetUi().InjectTouchPointer(xPx, yPx, false);
    }
}

void mnr_ios_destroy(void* handle) {
    if (!handle) return;
    auto* st = static_cast<IosHostState*>(handle);
    st->app.Shutdown();
    delete st;
}

} // extern "C"
