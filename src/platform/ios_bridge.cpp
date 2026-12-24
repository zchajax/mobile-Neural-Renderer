#include "platform/ios_bridge.h"
#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"

extern "C" {

void* mnr_ios_create(void* caMetalLayer, uint32_t width, uint32_t height,
                     const char* bundleResourceDir, const char* documentsDir) {
    if (bundleResourceDir) mnr::FileSystem::SetBaseDir(bundleResourceDir);
    if (documentsDir) mnr::FileSystem::SetWritableDir(documentsDir);

    auto* app = new mnr::RendererApp();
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
        VkMetalSurfaceCreateInfoEXT ci{};
        ci.sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT;
        ci.pLayer = caMetalLayer;
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        if (vkCreateMetalSurfaceEXT(inst, &ci, nullptr, &surf) != VK_SUCCESS) return VK_NULL_HANDLE;
        return surf;
#else
        (void)inst; (void)caMetalLayer;
        return VK_NULL_HANDLE;
#endif
    };

    if (!app->Initialize(cfg)) {
        delete app;
        return nullptr;
    }
    return app;
}

void mnr_ios_resize(void* handle, uint32_t width, uint32_t height) {
    if (!handle) return;
    static_cast<mnr::RendererApp*>(handle)->OnWindowResized(width, height);
}

void mnr_ios_render_frame(void* handle) {
    if (!handle) return;
    static_cast<mnr::RendererApp*>(handle)->RenderFrame();
}

void mnr_ios_touch_orbit(void* handle, float deltaYawDeg, float deltaPitchDeg) {
    if (!handle) return;
    static_cast<mnr::RendererApp*>(handle)->GetCamera().Orbit(deltaYawDeg, deltaPitchDeg);
}

void mnr_ios_touch_zoom(void* handle, float deltaZoom) {
    if (!handle) return;
    static_cast<mnr::RendererApp*>(handle)->GetCamera().Zoom(deltaZoom);
}

void mnr_ios_destroy(void* handle) {
    if (!handle) return;
    auto* app = static_cast<mnr::RendererApp*>(handle);
    app->Shutdown();
    delete app;
}

} // extern "C"
