#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"
#include "rhi/VulkanCommon.h"

#include <android_native_app_glue.h>
#include <android/input.h>
#include <jni.h>

#if defined(MNR_ENABLE_IMGUI)
#include <imgui_impl_android.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

namespace {

// Mobile game-style dual-zone multi-touch controller:
// - Left 45% of screen: Floating Virtual Joystick (simultaneous walk movement)
// - Right 55% of screen: Swipe to rotate look camera (simultaneous with left thumb walking!)
struct AndroidAppState {
    std::unique_ptr<mnr::RendererApp> app;
    bool initialized = false;
    bool finishing = false;
    uint32_t winWidth = 1920;
    uint32_t winHeight = 1080;

    int32_t joyPointerId = -1;
    glm::vec2 joyOrigin{0.0f};
    float joyRadius = 110.0f;

    int32_t lookPointerId = -1;
    glm::vec2 lookLast{0.0f};
};

int32_t HandleInputEvent(android_app* androidApp, AInputEvent* event) {
    auto* state = static_cast<AndroidAppState*>(androidApp->userData);
    if (!state || !state->initialized || !state->app) return 0;

#if defined(MNR_ENABLE_IMGUI)
    ImGui_ImplAndroid_HandleInputEvent(event);
#endif

    if (AInputEvent_getType(event) != AINPUT_EVENT_TYPE_MOTION) return 0;

    int32_t fullAction = AMotionEvent_getAction(event);
    int32_t action = fullAction & AMOTION_EVENT_ACTION_MASK;
    int32_t actionIdx = (fullAction & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >> AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT;
    size_t ptrCount = AMotionEvent_getPointerCount(event);
    const float splitX = static_cast<float>(state->winWidth) * 0.45f;
    state->joyRadius = std::clamp(static_cast<float>(state->winHeight) * 0.11f, 70.0f, 160.0f);

    if (action == AMOTION_EVENT_ACTION_DOWN || action == AMOTION_EVENT_ACTION_POINTER_DOWN) {
        int32_t pid = AMotionEvent_getPointerId(event, actionIdx);
        float x = AMotionEvent_getX(event, actionIdx);
        float y = AMotionEvent_getY(event, actionIdx);
        if (state->app->GetUi().WantCaptureMouse() || state->app->GetUi().IsPointOverUi(x, y)) {
            return 1;
        }

        if (x < splitX && state->joyPointerId < 0 &&
            state->app->GetSettings().cameraMode == mnr::CameraMode::UEFreeFly) {
            state->joyPointerId = pid;
            state->joyOrigin = {x, y};
            state->app->SetVirtualJoystick(true, state->joyOrigin, state->joyOrigin, state->joyRadius, {0.0f, 0.0f});
        } else if (state->lookPointerId < 0) {
            state->lookPointerId = pid;
            state->lookLast = {x, y};
        }
    } else if (action == AMOTION_EVENT_ACTION_MOVE) {
        for (size_t i = 0; i < ptrCount; ++i) {
            int32_t pid = AMotionEvent_getPointerId(event, i);
            float x = AMotionEvent_getX(event, i);
            float y = AMotionEvent_getY(event, i);

            if (pid == state->joyPointerId) {
                glm::vec2 delta = glm::vec2(x, y) - state->joyOrigin;
                float len = glm::length(delta);
                if (len > state->joyRadius) {
                    delta = delta * (state->joyRadius / len);
                }
                glm::vec2 knob = state->joyOrigin + delta;
                // Screen Y-down -> forward is -delta.y
                glm::vec2 axis(delta.x / state->joyRadius, -delta.y / state->joyRadius);
                state->app->SetVirtualJoystick(true, state->joyOrigin, knob, state->joyRadius, axis);
            } else if (pid == state->lookPointerId) {
                float dx = x - state->lookLast.x;
                float dy = y - state->lookLast.y;
                state->lookLast = {x, y};
                state->app->HandleMobileLookDrag(dx, dy);
            }
        }
    } else if (action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_POINTER_UP ||
               action == AMOTION_EVENT_ACTION_CANCEL) {
        int32_t pid = AMotionEvent_getPointerId(event, actionIdx);
        if (action == AMOTION_EVENT_ACTION_CANCEL || pid == state->joyPointerId) {
            state->joyPointerId = -1;
            state->app->SetVirtualJoystick(false, state->joyOrigin, state->joyOrigin, state->joyRadius, {0.0f, 0.0f});
        }
        if (action == AMOTION_EVENT_ACTION_CANCEL || pid == state->lookPointerId) {
            state->lookPointerId = -1;
        }
    }

    return 1;
}

struct AndroidLaunchOverrides {
    bool valid = true;
    bool hasCustomCam = false;
    glm::vec3 camTarget{0.0f};
    float camDist = 6.0f;
    float camYaw = 0.0f;
    float camPitch = 0.0f;
};

void ApplyIntentLaunchOverrides(android_app* androidApp, mnr::AppConfig& cfg, AndroidLaunchOverrides& outCam) {
    if (!androidApp || !androidApp->activity || !androidApp->activity->vm || !androidApp->activity->clazz) return;
    JavaVM* vm = androidApp->activity->vm;
    JNIEnv* env = nullptr;
    bool attached = false;
    jint envRc = vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6);
    if (envRc == JNI_EDETACHED) {
        if (vm->AttachCurrentThread(&env, nullptr) != JNI_OK || !env) return;
        attached = true;
    } else if (envRc != JNI_OK || !env) {
        return;
    }

    auto clearJniExc = [&]() {
        if (env->ExceptionCheck()) env->ExceptionClear();
    };

    auto readExtra = [&](jobject intent, jmethodID midGetStr, const char* key) -> std::string {
        jstring jKey = env->NewStringUTF(key);
        if (!jKey) {
            clearJniExc();
            return {};
        }
        auto jVal = static_cast<jstring>(env->CallObjectMethod(intent, midGetStr, jKey));
        env->DeleteLocalRef(jKey);
        if (env->ExceptionCheck()) {
            env->ExceptionClear();
            if (jVal) env->DeleteLocalRef(jVal);
            return {};
        }
        if (!jVal) return {};
        const char* chars = env->GetStringUTFChars(jVal, nullptr);
        if (!chars) {
            clearJniExc();
            env->DeleteLocalRef(jVal);
            return {};
        }
        std::string res(chars);
        env->ReleaseStringUTFChars(jVal, chars);
        env->DeleteLocalRef(jVal);
        return res;
    };

    jclass actCls = env->GetObjectClass(androidApp->activity->clazz);
    jmethodID midGetIntent = actCls ? env->GetMethodID(actCls, "getIntent", "()Landroid/content/Intent;") : nullptr;
    if (!midGetIntent) clearJniExc();
    jobject intent = midGetIntent ? env->CallObjectMethod(androidApp->activity->clazz, midGetIntent) : nullptr;
    if (env->ExceptionCheck()) { env->ExceptionClear(); intent = nullptr; }

    if (intent) {
        jclass intCls = env->GetObjectClass(intent);
        jmethodID midGetStr = intCls ? env->GetMethodID(intCls, "getStringExtra", "(Ljava/lang/String;)Ljava/lang/String;") : nullptr;
        if (!midGetStr) clearJniExc();
        if (midGetStr) {
            auto& s = cfg.initialSettings;
            const std::string scene = readExtra(intent, midGetStr, "scene");
            if (scene == "nss") s.scenePreset = mnr::ScenePreset::SubPixelStress_NSS;
            else if (scene == "cornell") s.scenePreset = mnr::ScenePreset::CornellBox_GI;
            else if (scene == "sponza") s.scenePreset = mnr::ScenePreset::SponzaAtrium_MultiLight;
            else if (scene == "materials") s.scenePreset = mnr::ScenePreset::MaterialGallery_NTC;
            else if (scene == "texlab") s.scenePreset = mnr::ScenePreset::TextureCompressionLab;
            else if (scene == "gilab") s.scenePreset = mnr::ScenePreset::DynamicGiLab;

            const std::string labCase = readExtra(intent, midGetStr, "lab_case");
            if (!labCase.empty() && mnr::IsValidLabCaseName(labCase)) {
                cfg.initialLabControls.caseName = labCase;
            }
            const std::string labSeed = readExtra(intent, midGetStr, "lab_seed");
            if (!labSeed.empty()) {
                cfg.initialLabControls.worldSeed = static_cast<uint32_t>(std::strtoul(labSeed.c_str(), nullptr, 10));
            }
            const std::string labFrame = readExtra(intent, midGetStr, "lab_frame");
            if (!labFrame.empty()) {
                cfg.initialLabControls.logicalFrame = static_cast<uint32_t>(std::max(0, std::atoi(labFrame.c_str())));
                cfg.initialLabControls.playing = false;
                cfg.initialLabControls.forceColdHistory = true;
            }
            const std::string labCal = readExtra(intent, midGetStr, "lab_calibrate");
            if (labCal == "0" || labCal == "false") cfg.initialLabControls.calibrateMode = false;
            else if (labCal == "1" || labCal == "true") cfg.initialLabControls.calibrateMode = true;

            const std::string snapshot = readExtra(intent, midGetStr, "lab_snapshot");
            if (!snapshot.empty()) {
                // Intent values are untrusted. Accept only an app-local filename, never a path.
                constexpr const char* allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
                if (scene != "gilab" || !labCase.empty() || !labSeed.empty() || !labFrame.empty() ||
                    !androidApp->activity->externalDataPath || androidApp->activity->externalDataPath[0] == '\0' ||
                    snapshot.size() > 96 || snapshot.front() == '.' ||
                    snapshot.find_first_not_of(allowed) != std::string::npos ||
                    snapshot.size() <= 6 || snapshot.compare(snapshot.size() - 6, 6, ".mnrgi") != 0) {
                    MNR_LOG_ERROR("Invalid lab_snapshot launch. Use scene=gilab and a local *.mnrgi filename only.");
                    outCam.valid = false;
                } else {
                    cfg.labSnapshotPath = mnr::FileSystem::JoinPath(androidApp->activity->externalDataPath, snapshot);
                }
            }

            const std::string labTransport = readExtra(intent, midGetStr, "lab_transport");
            if (!labTransport.empty()) {
                if (scene != "gilab" || cfg.labSnapshotPath.empty()) {
                    MNR_LOG_ERROR("Invalid lab_transport launch: requires scene=gilab and valid lab_snapshot.");
                    outCam.valid = false;
                } else if (labTransport == "off") {
                    cfg.labTransportMode = mnr::LabTransportMode::Off;
                } else if (labTransport == "inputs") {
                    cfg.labTransportMode = mnr::LabTransportMode::Inputs;
                } else if (labTransport == "b3") {
                    cfg.labTransportMode = mnr::LabTransportMode::B3;
                } else {
                    MNR_LOG_ERROR("Unknown lab_transport '%s' (expected off|inputs|b3).", labTransport.c_str());
                    outCam.valid = false;
                }
            }

            const std::string labTrDetail = readExtra(intent, midGetStr, "lab_transport_detail");
            if (!labTrDetail.empty()) {
                if (labTrDetail == "1" || labTrDetail == "true") {
                    if (cfg.labTransportMode == mnr::LabTransportMode::Off) {
                        MNR_LOG_ERROR("Invalid lab_transport_detail: requires lab_transport inputs|b3.");
                        outCam.valid = false;
                    } else {
                        cfg.labTransportDetail = true;
                    }
                } else if (labTrDetail != "0" && labTrDetail != "false") {
                    MNR_LOG_ERROR("Invalid lab_transport_detail '%s'.", labTrDetail.c_str());
                    outCam.valid = false;
                }
            }

            const std::string labPerfCsv = readExtra(intent, midGetStr, "lab_perf_csv");
            if (!labPerfCsv.empty()) {
                constexpr const char* allowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
                if (scene != "gilab" || !androidApp->activity->externalDataPath ||
                    androidApp->activity->externalDataPath[0] == '\0' ||
                    labPerfCsv.size() > 96 || labPerfCsv.front() == '.' ||
                    labPerfCsv.find_first_not_of(allowed) != std::string::npos ||
                    labPerfCsv.size() <= 4 || labPerfCsv.compare(labPerfCsv.size() - 4, 4, ".csv") != 0) {
                    MNR_LOG_ERROR("Invalid lab_perf_csv: use scene=gilab and a local *.csv filename only.");
                    outCam.valid = false;
                } else {
                    cfg.labPerfCsvPath = mnr::FileSystem::JoinPath(androidApp->activity->externalDataPath, labPerfCsv);
                }
            }

            const std::string labPerfFrames = readExtra(intent, midGetStr, "lab_perf_frames");
            if (!labPerfFrames.empty()) {
                char* endPtr = nullptr;
                long parsed = std::strtol(labPerfFrames.c_str(), &endPtr, 10);
                if (!endPtr || *endPtr != '\0' || parsed < 1 || parsed > 200000 || cfg.labPerfCsvPath.empty()) {
                    MNR_LOG_ERROR("Invalid lab_perf_frames '%s' (requires lab_perf_csv and 1..200000).", labPerfFrames.c_str());
                    outCam.valid = false;
                } else {
                    cfg.labPerfMaxFrames = static_cast<uint32_t>(parsed);
                }
            }

            const std::string fpsCapStr = readExtra(intent, midGetStr, "fps_cap");
            if (!fpsCapStr.empty()) {
                char* endPtr = nullptr;
                long parsed = std::strtol(fpsCapStr.c_str(), &endPtr, 10);
                if (!endPtr || *endPtr != '\0' || parsed < 0 || parsed > 240) {
                    MNR_LOG_ERROR("Invalid fps_cap '%s' (expected integer 0..240).", fpsCapStr.c_str());
                    outCam.valid = false;
                } else {
                    s.targetFpsCap = static_cast<int>(parsed);
                }
            }

            const std::string texMode = readExtra(intent, midGetStr, "tex_mode");
            if (texMode == "raw" || texMode == "uncompressed") s.texCompressionMode = mnr::TextureCompressionMode::Uncompressed;
            else if (texMode == "astc4x4") s.texCompressionMode = mnr::TextureCompressionMode::Astc4x4;
            else if (texMode == "astc6x6") s.texCompressionMode = mnr::TextureCompressionMode::Astc6x6;
            else if (texMode == "astc8x8") s.texCompressionMode = mnr::TextureCompressionMode::Astc8x8;
            else if (texMode == "ntc" || texMode == "ntc_streaming") s.texCompressionMode = mnr::TextureCompressionMode::NtcStreaming;
            else if (texMode == "ntc_transcode" || texMode == "transcode") s.texCompressionMode = mnr::TextureCompressionMode::NtcTranscode;
            else if (texMode == "ntc_inline" || texMode == "inline") s.texCompressionMode = mnr::TextureCompressionMode::NtcInline;

            const std::string inlineFast = readExtra(intent, midGetStr, "ntc_inline_fast");
            if (inlineFast == "1" || inlineFast == "true") s.ntcInlineFast32 = true;

            const std::string texBudget = readExtra(intent, midGetStr, "tex_budget");
            if (texBudget == "1" || texBudget == "true") s.texBudgetMode = true;

            const std::string fp16Str = readExtra(intent, midGetStr, "fp16");
            if (fp16Str == "0" || fp16Str == "false") s.useFp16Hint = false;

            const std::string ntcBe = readExtra(intent, midGetStr, "ntc_backend");
            if (ntcBe == "auto") s.ntcBackendPref = 0;
            else if (ntcBe == "gpu" || ntcBe == "fp16") s.ntcBackendPref = 1;
            else if (ntcBe == "npu" || ntcBe == "nnapi") s.ntcBackendPref = 2;
            else if (ntcBe == "gpu32" || ntcBe == "fp32") s.ntcBackendPref = 3;

            const std::string ntcMip = readExtra(intent, midGetStr, "ntc_mip");
            if (!ntcMip.empty()) {
                char* endPtr = nullptr;
                long parsed = std::strtol(ntcMip.c_str(), &endPtr, 10);
                if (endPtr != ntcMip.c_str()) {
                    s.ntcTargetMip = static_cast<int>(std::clamp<long>(parsed, 0L, 2L));
                }
            }

            const std::string ntcTier = readExtra(intent, midGetStr, "ntc_tier");
            if (ntcTier == "medium" || ntcTier == "med") s.ntcBitrateTier = mnr::NtcBitrateTier::Medium;
            else if (ntcTier == "high" || ntcTier == "hq") s.ntcBitrateTier = mnr::NtcBitrateTier::High;
            else if (ntcTier == "low" || ntcTier == "compact") s.ntcBitrateTier = mnr::NtcBitrateTier::Low;
            else if (ntcTier == "mixed" || ntcTier == "moba") s.ntcBitrateTier = mnr::NtcBitrateTier::Mixed;

            const std::string scale = readExtra(intent, midGetStr, "scale");
            if (!scale.empty()) {
                char* endPtr = nullptr;
                float parsed = std::strtof(scale.c_str(), &endPtr);
                if (endPtr != scale.c_str() && std::isfinite(parsed)) {
                    s.renderScale = std::clamp(parsed, 0.25f, 1.0f);
                }
            }

            const std::string split = readExtra(intent, midGetStr, "split");
            if (split == "1" || split == "true") {
                s.texSplitCompare = true;
                s.debugView = mnr::DebugViewMode::SplitCompare;
            }
            const std::string view = readExtra(intent, midGetStr, "view");
            if (view == "final") s.debugView = mnr::DebugViewMode::FinalComposite;
            else if (view == "split") s.debugView = mnr::DebugViewMode::SplitCompare;
            else if (view == "texerr") s.debugView = mnr::DebugViewMode::CompressionError;

            const std::string loupe = readExtra(intent, midGetStr, "loupe");
            if (loupe == "1" || loupe == "true") s.enableLoupe = true;

            const std::string showUi = readExtra(intent, midGetStr, "show_ui");
            if (showUi == "0" || showUi == "false") s.showImGui = false;

            const std::string camStr = readExtra(intent, midGetStr, "cam");
            if (!camStr.empty()) {
                float v[6]{};
                if (std::sscanf(camStr.c_str(), "%f,%f,%f,%f,%f,%f",
                                &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]) == 6 &&
                    std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]) &&
                    std::isfinite(v[3]) && std::isfinite(v[4]) && std::isfinite(v[5]) &&
                    v[3] > 0.05f) {
                    outCam.hasCustomCam = true;
                    outCam.camTarget = {v[0], v[1], v[2]};
                    outCam.camDist = v[3];
                    outCam.camYaw = v[4];
                    outCam.camPitch = v[5];
                }
            }
            if (!scene.empty() || !texMode.empty() || !ntcBe.empty() || !ntcMip.empty() || !ntcTier.empty() || !inlineFast.empty() || !texBudget.empty()) {
                MNR_LOG_INFO("Android Intent overrides: scene='%s' tex_mode='%s' ntc_backend='%s' ntc_mip='%s' ntc_tier='%s' inline_fast='%s' tex_budget='%s' scale='%s' split='%s' loupe='%s'",
                             scene.c_str(), texMode.c_str(), ntcBe.c_str(), ntcMip.c_str(), ntcTier.c_str(), inlineFast.c_str(),
                             texBudget.c_str(), scale.c_str(), split.c_str(), loupe.c_str());
            }
        }
        if (intCls) env->DeleteLocalRef(intCls);
        env->DeleteLocalRef(intent);
    }
    if (actCls) env->DeleteLocalRef(actCls);
    if (attached) vm->DetachCurrentThread();
}

void InitWindowIfReady(android_app* androidApp, AndroidAppState* state) {
    if (!androidApp->window || state->finishing) return;
    if (state->app) {
        state->app->Shutdown();
        state->app.reset();
        state->initialized = false;
        state->joyPointerId = -1;
        state->lookPointerId = -1;
    }
    const int32_t rawW = ANativeWindow_getWidth(androidApp->window);
    const int32_t rawH = ANativeWindow_getHeight(androidApp->window);
    if (rawW <= 0 || rawH <= 0) {
        MNR_LOG_WARN("Window extent not ready (%dx%d); deferring renderer init until resize", rawW, rawH);
        return;
    }
    mnr::FileSystem::SetAndroidAssetManager(androidApp->activity->assetManager);
    if (androidApp->activity->externalDataPath) {
        mnr::FileSystem::SetWritableDir(androidApp->activity->externalDataPath);
    } else if (androidApp->activity->internalDataPath) {
        mnr::FileSystem::SetWritableDir(androidApp->activity->internalDataPath);
    }

    state->winWidth = static_cast<uint32_t>(rawW);
    state->winHeight = static_cast<uint32_t>(rawH);

    state->app = std::make_unique<mnr::RendererApp>();
    mnr::AppConfig cfg{};
    cfg.width = state->winWidth;
    cfg.height = state->winHeight;
    cfg.isMobileUi = true;
    cfg.nativeWindowHandle = androidApp->window;
    // Apply Mobile High preset first so optional ADB Intent extras cleanly override individual fields
    mnr::ApplyMobileQualityPreset(cfg.initialSettings, mnr::MobileQualityPreset::High);
    AndroidLaunchOverrides launchCam{};
    ApplyIntentLaunchOverrides(androidApp, cfg, launchCam);
    if (!launchCam.valid) {
        state->finishing = true;
        ANativeActivity_finish(androidApp->activity);
        return;
    }
    cfg.extraPlatformExtensions = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME
    };
    ANativeWindow* win = androidApp->window;
    cfg.createVulkanSurfaceFn = [win](void* rawInst) -> uint64_t {
        VkAndroidSurfaceCreateInfoKHR ci{};
        ci.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
        ci.window = win;
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        auto inst = static_cast<VkInstance>(rawInst);
        if (vkCreateAndroidSurfaceKHR(inst, &ci, nullptr, &surf) != VK_SUCCESS) return 0u;
        uint64_t out = 0u;
        std::memcpy(&out, &surf, sizeof(surf));
        return out;
    };
    state->initialized = state->app->Initialize(cfg);
    if (!state->initialized && !cfg.labSnapshotPath.empty()) {
        state->finishing = true;
        ANativeActivity_finish(androidApp->activity);
    }
    if (state->initialized && launchCam.hasCustomCam) {
        state->app->GetLabControls().hasCustomCamOverride = true;
        state->app->GetLabControls().lockCamera = false;
        state->app->GetCamera().SetTarget(launchCam.camTarget, launchCam.camDist,
                                          launchCam.camYaw, launchCam.camPitch);
    }
}

void HandleAppCmd(android_app* androidApp, int32_t cmd) {
    auto* state = static_cast<AndroidAppState*>(androidApp->userData);
    switch (cmd) {
        case APP_CMD_INIT_WINDOW: {
            InitWindowIfReady(androidApp, state);
            break;
        }
        case APP_CMD_TERM_WINDOW: {
            if (state->app) {
                state->app->Shutdown();
                state->app.reset();
            }
            state->initialized = false;
            state->joyPointerId = -1;
            state->lookPointerId = -1;
            break;
        }
        case APP_CMD_WINDOW_RESIZED: {
            if (!androidApp->window) break;
            if (!state->initialized) {
                InitWindowIfReady(androidApp, state);
            } else {
                const int32_t rawW = ANativeWindow_getWidth(androidApp->window);
                const int32_t rawH = ANativeWindow_getHeight(androidApp->window);
                if (rawW > 0 && rawH > 0) {
                    state->winWidth = static_cast<uint32_t>(rawW);
                    state->winHeight = static_cast<uint32_t>(rawH);
                    state->app->OnWindowResized(state->winWidth, state->winHeight);
                }
            }
            break;
        }
        default:
            break;
    }
}

} // namespace

void android_main(android_app* androidApp) {
    AndroidAppState state{};
    androidApp->userData = &state;
    androidApp->onAppCmd = HandleAppCmd;
    androidApp->onInputEvent = HandleInputEvent;

    auto nextFrameTime = std::chrono::steady_clock::now();
    bool hasPaceAnchor = false;

    while (true) {
        int events = 0;
        android_poll_source* source = nullptr;

        // Non-blocking event-loop frame pacing via ALooper_pollOnce timeout:
        // wakes immediately on touch input, resize, or APP_CMD_TERM_WINDOW!
        int timeout = state.initialized ? 0 : -1;
        if (state.initialized && state.app) {
            const int fpsCap = state.app->GetSettings().targetFpsCap;
            if (fpsCap > 0 && hasPaceAnchor) {
                const auto now = std::chrono::steady_clock::now();
                if (now < nextFrameTime) {
                    const auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(nextFrameTime - now).count();
                    if (remUs > 500) {
                        timeout = static_cast<int>(std::max<int64_t>(1, remUs / 1000));
                    }
                }
            } else {
                hasPaceAnchor = false;
            }
        }

        while (ALooper_pollOnce(timeout, nullptr, &events, reinterpret_cast<void**>(&source)) >= 0) {
            if (source) source->process(androidApp, source);
            if (androidApp->destroyRequested != 0) {
                if (state.app) state.app->Shutdown();
                return;
            }
            timeout = 0;
        }

        if (state.initialized && state.app) {
            const int preFpsCap = state.app->GetSettings().targetFpsCap;
            const auto frameStart = std::chrono::steady_clock::now();
            if (preFpsCap > 0 && hasPaceAnchor && frameStart < nextFrameTime) {
                const auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(nextFrameTime - frameStart).count();
                if (remUs > 500) {
                    // Woke early on an input/lifecycle event; keep servicing ALooper until next frame slot
                    continue;
                }
            }
            state.app->RenderFrame();
            if (state.app->HasRenderError() || state.app->IsLabPerfFinished()) {
                if (state.app->HasLabPerfError()) {
                    MNR_LOG_ERROR("Lab perf CSV write failed; terminating Android benchmark activity.");
                }
                state.initialized = false;
                state.finishing = true;
                ANativeActivity_finish(androidApp->activity);
                continue;
            }
            const int postFpsCap = state.app->GetSettings().targetFpsCap;
            if (postFpsCap > 0) {
                const auto period = std::chrono::nanoseconds(1000000000LL / postFpsCap);
                if (!hasPaceAnchor || frameStart > nextFrameTime + period) {
                    nextFrameTime = frameStart + period;
                } else {
                    nextFrameTime += period;
                }
                hasPaceAnchor = true;
            } else {
                hasPaceAnchor = false;
            }
        } else {
            hasPaceAnchor = false;
        }
    }
}
