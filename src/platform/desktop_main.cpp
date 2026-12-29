#include "app/RendererApp.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <GLFW/glfw3.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#define GLFW_EXPOSE_NATIVE_WIN32
#include <GLFW/glfw3native.h>
#include <imm.h>
#endif

#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

namespace {

struct DesktopInputState {
    mnr::RendererApp* app = nullptr;
    bool leftDragging = false;
    bool rightDragging = false;
    bool middleDragging = false;
    bool cursorCaptured = false;
    bool skipNextCursorDelta = false;
    double lastX = 0.0;
    double lastY = 0.0;
};

static void DisableWindowIme(GLFWwindow* window) {
#if defined(_WIN32)
    if (!window) return;
    if (HWND hwnd = glfwGetWin32Window(window)) {
        // Detach Win32/TSF IME context from the 3D viewport HWND so WASD/QE/Shift
        // never pop up CJK candidate bars or hijack keys via VK_PROCESSKEY.
        ImmAssociateContextEx(hwnd, nullptr, 0);
    }
#else
    (void)window;
#endif
}

static void SetViewportCursorCapture(GLFWwindow* window, DesktopInputState* st, bool capture) {
    if (!window || !st || st->cursorCaptured == capture) return;
    st->cursorCaptured = capture;
    glfwSetInputMode(window, GLFW_CURSOR, capture ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    if (st->app) {
        st->app->GetUi().SetViewportMouseCaptured(capture);
    }
    glfwGetCursorPos(window, &st->lastX, &st->lastY);
    st->skipNextCursorDelta = true;
}

void PrintHelp() {
    MNR_LOG_INFO(
        "MobileNeuralRenderer Desktop CLI:\n"
        "  --width <px>            Display width (default 1280)\n"
        "  --height <px>           Display height (default 720)\n"
        "  --scale <0.25..1.0>     Internal render scale (default 0.5)\n"
        "  --gltf <path>           Load custom glTF 2.0 / .glb scene\n"
        "  --scene <nss|cornell|sponza|materials|texlab|gilab> Select built-in benchmark scene\n"
        "  --lab-case <name>       DynamicGI_Lab case (door, black, off-open, off-closed, pan, maze, maze-closed, power, door-step, ...)\n"
        "  --lab-seed <uint>       DynamicGI_Lab world seed (default 0 = room_v1)\n"
        "  --lab-frame <f>         DynamicGI_Lab fixed cold-start frame (requires --frames 1)\n"
        "  --lab-snapshot <file>   Replay a frozen MNRGI world instead of --lab-case/seed/frame\n"
        "  --lab-transport <off|inputs|b3> Run fixed world-point GPU E4/B3 prototype (requires --lab-snapshot)\n"
        "  --lab-transport-detail  Emit per-stage GPU timestamps inside LabTransportPass\n"
        "  --lab-perf-csv <file>   Write per-frame raw CPU/GPU timing samples to CSV on completion\n"
        "  --lab-solver <none>     DynamicGI_Lab GI solver (default none)\n"
        "  --lab-calibrate         Enforce calibrated DynamicGI_Lab pure-Lambert lighting switches\n"
        "  --lab-dump <dir>        Write DynamicGI_Lab run directory (manifest.json + frames/)\n"
        "  --lab-capture <f,...>   Comma-separated logical frames to read back full GPU images\n"
        "  --lab-self-test         Run pure-CPU DynamicGI_Lab unit assertions and exit\n"
        "  --tex-mode <raw|astc4x4|astc6x6|astc8x8|ntc|ntc_transcode|ntc_inline> Select TexLab PBR mode\n"
        "  --ntc-backend <auto|gpu|npu|gpu32>      Select Mobile NTC tile decoder backend\n"
        "  --ntc-mip <0|1|2>                       Select unified .mntc device-tier mip cap (1024/512/256)\n"
        "  --ntc-tier <medium|high|low|mixed>      Select per-asset bitrate tier (4.78/9.53/2.40 bpp or Mixed MOBA)\n"
        "  --ntc-inline-fast                       Use distilled Fast 32-wide mobile MLP (4.67x fewer MACs) in NTC-Inline\n"
        "  --tex-budget                            Production Budget Mode: zero-residual VRAM (no Raw preload, free post-bake latents/NPU)\n"
        "  --tex-split                             A/B split compares Raw vs Compressed PBR in TexLab\n"
        "  --gi <off|ambient|neural>               Select GI mode (default neural)\n"
        "  --gi-backend <auto|gpu|dml|cpu|qnn|mtk|coreml|nnapi> Select Neural GI runtime backend\n"
        "  --gi-grid-scale <high|medium|low>       Select Neural GI coarse grid scale (1/2, 1/3, 1/4)\n"
        "  --gi-int8                               Compress UV2 Lightmap to per-channel INT8 (50%% VRAM)\n"
        "  --gtao-half-res                         Run Mobile Half-Res GTAO with bilateral upsample\n"
        "  --quality <low|medium|high|ultra>       Apply mobile scalability preset\n"
        "  --fps-cap <0|60|90|120>                 Target frame-rate cap for thermal pacing\n"
        "  --gi-sync                               Force 0-frame synchronous NPU mode\n"
        "  --gi-split                              A/B split compares Direct vs Neural GI\n"
        "  --no-fp16                               Force FP32 GPU compute shaders instead of FP16 f16vec4\n"
        "  --tod                                   Enable dynamic Time-Of-Day (Sun + Shadows + GI)\n"
        "  --tod-hour <5.0..20.0>                  Enable TOD at exact solar hour (e.g. 6.4, 12.0, 17.4, 19.5)\n"
        "  --tod-jump <frame:hour[,frame:hour]>    Schedule same-process discrete TOD jumps for GI history invalidation tests\n"
        "  --tod-auto                              Enable automatic Time-Of-Day progression\n"
        "  --mode <off|upscale|mlp>                Neural upscale/post pass mode (default off)\n"
        "  --view <final|split|lowres|albedo|normal|roughness|motion|depth|error|gi|ao|ibl|texerr>\n"
        "  --loupe                 Enable 4x Twin Same-Pixel Magnifier Loupe\n"
        "  --weights-upscaler <f>  Load .mnrw upscaler weights\n"
        "  --weights-mlp <f>       Load .mnrw inline MLP weights\n"
        "  --headless              Run offscreen without a window\n"
        "  --frames <N>            Run N frames then exit (default 16 in headless)\n"
        "  --benchmark <dir>       Run deterministic benchmark & save CSV/JSON\n"
        "  --dump-dataset <dir>    Dump G-Buffer + Neural dataset on final frame\n"
        "  --export-gi-layout <f>  Export exact static UV2 Lightmap Atlas layout JSON and exit\n"
        "  --screenshot <png>      Save PNG screenshot on final frame\n"
        "  --cam <tx,ty,tz,d,y,p>  Override initial camera target, distance, yaw, pitch\n"
        "  --no-vsync              Disable VSync for uncapped FPS measurement");
}

} // namespace

int main(int argc, char** argv) {
    // Set executable directory as base search path for shaders/assets
    std::string exePath = (argc > 0 && argv[0]) ? argv[0] : ".";
    size_t slash = exePath.find_last_of("/\\");
    std::string exeDir = (slash != std::string::npos) ? exePath.substr(0, slash) : ".";
    mnr::FileSystem::SetBaseDir(exeDir);
    mnr::FileSystem::SetWritableDir(".");

    mnr::AppConfig cfg{};
    uint32_t maxFrames = 0;
    std::string benchmarkDir;
    std::string dumpDatasetDir;
    std::string exportGiLayoutPath;
    std::string screenshotPath;
    bool hasCustomCam = false;
    glm::vec3 camTarget{0.0f};
    float camDist = 6.0f, camYaw = 0.0f, camPitch = 0.0f;
    bool hasExplicitFrames = false;
    bool hasZeroDimRequest = false;
    bool runLabSelfTest = false;
    bool hasLabScript = false;
    bool hasLabTransportArg = false;
    struct ScheduledTodJump { uint32_t frame; float hour; };
    std::vector<ScheduledTodJump> todJumps;

    auto parseStrictU32 = [](const std::string& tok, uint32_t& out) -> bool {
        if (tok.empty()) return false;
        for (unsigned char c : tok) {
            if (c < '0' || c > '9') return false;
        }
        errno = 0;
        char* endp = nullptr;
        unsigned long long v = std::strtoull(tok.c_str(), &endp, 10);
        if (errno == ERANGE || !endp || *endp != '\0' || v > UINT32_MAX) return false;
        out = static_cast<uint32_t>(v);
        return true;
    };

    {
        std::string cliJoined;
        for (int ci = 1; ci < argc; ++ci) {
            if (ci > 1) cliJoined.push_back(' ');
            cliJoined += argv[ci];
        }
        cfg.labCliSummary = std::move(cliJoined);
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nextArg = [&]() -> std::string {
            return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
        };
        if (a == "--help" || a == "-h") { PrintHelp(); return 0; }
        else if (a == "--lab-self-test") { runLabSelfTest = true; }
        else if (a == "--width") {
            std::string ws = nextArg();
            uint32_t wv = 0;
            if (!parseStrictU32(ws, wv)) {
                MNR_LOG_ERROR("Invalid --width '%s' (expected non-negative integer)", ws.c_str());
                return 1;
            }
            if (wv == 0) hasZeroDimRequest = true;
            cfg.width = std::max(1u, wv);
        } else if (a == "--height") {
            std::string hs = nextArg();
            uint32_t hv = 0;
            if (!parseStrictU32(hs, hv)) {
                MNR_LOG_ERROR("Invalid --height '%s' (expected non-negative integer)", hs.c_str());
                return 1;
            }
            if (hv == 0) hasZeroDimRequest = true;
            cfg.height = std::max(1u, hv);
        }
        else if (a == "--scale") cfg.initialSettings.renderScale = static_cast<float>(std::atof(nextArg().c_str()));
        else if (a == "--gltf") cfg.gltfPath = nextArg();
        else if (a == "--scene") {
            std::string s = nextArg();
            if (s == "nss") cfg.initialSettings.scenePreset = mnr::ScenePreset::SubPixelStress_NSS;
            else if (s == "cornell") cfg.initialSettings.scenePreset = mnr::ScenePreset::CornellBox_GI;
            else if (s == "sponza") cfg.initialSettings.scenePreset = mnr::ScenePreset::SponzaAtrium_MultiLight;
            else if (s == "materials") cfg.initialSettings.scenePreset = mnr::ScenePreset::MaterialGallery_NTC;
            else if (s == "texlab") cfg.initialSettings.scenePreset = mnr::ScenePreset::TextureCompressionLab;
            else if (s == "gilab") cfg.initialSettings.scenePreset = mnr::ScenePreset::DynamicGiLab;
            else {
                MNR_LOG_ERROR("Unknown --scene '%s'. Valid: nss, cornell, sponza, materials, texlab, gilab", s.c_str());
                return 1;
            }
        } else if (a == "--lab-case") {
            hasLabScript = true;
            std::string lc = nextArg();
            if (!mnr::IsValidLabCaseName(lc)) {
                MNR_LOG_ERROR("Unknown --lab-case '%s'.", lc.c_str());
                return 1;
            }
            cfg.initialLabControls.caseName = lc;
        } else if (a == "--lab-seed") {
            hasLabScript = true;
            std::string ls = nextArg();
            uint32_t v = 0;
            if (!parseStrictU32(ls, v)) {
                MNR_LOG_ERROR("Invalid --lab-seed '%s'", ls.c_str());
                return 1;
            }
            cfg.initialLabControls.worldSeed = v;
        } else if (a == "--lab-frame") {
            hasLabScript = true;
            std::string lf = nextArg();
            uint32_t v = 0;
            if (!parseStrictU32(lf, v)) {
                MNR_LOG_ERROR("Invalid --lab-frame '%s'", lf.c_str());
                return 1;
            }
            cfg.labFixedSingleFrame = true;
            cfg.initialLabControls.logicalFrame = v;
            cfg.initialLabControls.forceColdHistory = true;
            cfg.initialLabControls.playing = false;
        } else if (a == "--lab-snapshot") {
            if (!cfg.labSnapshotPath.empty()) return 1;
            cfg.labSnapshotPath = nextArg();
            if (cfg.labSnapshotPath.empty() || cfg.labSnapshotPath.rfind("--", 0) == 0) {
                MNR_LOG_ERROR("--lab-snapshot requires a file path.");
                return 1;
            }
        } else if (a == "--lab-transport") {
            if (hasLabTransportArg) {
                MNR_LOG_ERROR("Duplicate --lab-transport option.");
                return 1;
            }
            hasLabTransportArg = true;
            std::string tm = nextArg();
            if (tm == "off") cfg.labTransportMode = mnr::LabTransportMode::Off;
            else if (tm == "inputs") cfg.labTransportMode = mnr::LabTransportMode::Inputs;
            else if (tm == "b3") cfg.labTransportMode = mnr::LabTransportMode::B3;
            else {
                MNR_LOG_ERROR("Unknown --lab-transport '%s'. Valid: off, inputs, b3", tm.c_str());
                return 1;
            }
        } else if (a == "--lab-transport-detail") {
            cfg.labTransportDetail = true;
        } else if (a == "--lab-perf-csv") {
            if (!cfg.labPerfCsvPath.empty()) return 1;
            cfg.labPerfCsvPath = nextArg();
            if (cfg.labPerfCsvPath.empty() || cfg.labPerfCsvPath.rfind("--", 0) == 0) {
                MNR_LOG_ERROR("--lab-perf-csv requires a file path.");
                return 1;
            }
        } else if (a == "--lab-solver") {
            std::string sl = nextArg();
            mnr::LabSolverMode sm = mnr::LabSolverMode::None;
            if (!mnr::ParseLabSolverName(sl, sm)) {
                MNR_LOG_ERROR("Unknown --lab-solver '%s'. Valid: none", sl.c_str());
                return 1;
            }
            cfg.initialLabControls.solver = sm;
        } else if (a == "--lab-calibrate") {
            cfg.initialLabControls.calibrateMode = true;
        } else if (a == "--lab-dump") {
            if (!cfg.labDumpDir.empty()) return 1;
            cfg.labDumpDir = nextArg();
            if (cfg.labDumpDir.empty() || cfg.labDumpDir.rfind("--", 0) == 0) {
                MNR_LOG_ERROR("--lab-dump requires a directory path");
                return 1;
            }
        } else if (a == "--lab-capture") {
            std::string spec = nextArg();
            if (spec.empty() || spec.back() == ',') {
                MNR_LOG_ERROR("Invalid --lab-capture '%s' (expected comma-separated non-negative frame integers)", spec.c_str());
                return 1;
            }
            size_t pos = 0;
            while (pos < spec.size()) {
                size_t comma = spec.find(',', pos);
                std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
                uint32_t fv = 0;
                if (!parseStrictU32(tok, fv)) {
                    MNR_LOG_ERROR("Invalid frame token '%s' in --lab-capture", tok.c_str());
                    return 1;
                }
                cfg.labCaptureFrames.push_back(fv);
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (a.rfind("--lab-", 0) == 0) {
            MNR_LOG_ERROR("Unknown DynamicGI_Lab option: %s", a.c_str());
            return 1;
        } else if (a == "--tex-mode") {
            std::string tm = nextArg();
            if (tm == "raw" || tm == "uncompressed") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::Uncompressed;
            else if (tm == "astc4x4") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::Astc4x4;
            else if (tm == "astc6x6") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::Astc6x6;
            else if (tm == "astc8x8") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::Astc8x8;
            else if (tm == "ntc" || tm == "ntc_streaming") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::NtcStreaming;
            else if (tm == "ntc_transcode" || tm == "transcode") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::NtcTranscode;
            else if (tm == "ntc_inline" || tm == "inline") cfg.initialSettings.texCompressionMode = mnr::TextureCompressionMode::NtcInline;
        } else if (a == "--ntc-backend") {
            std::string nb = nextArg();
            if (nb == "auto") cfg.initialSettings.ntcBackendPref = 0;
            else if (nb == "gpu" || nb == "fp16") cfg.initialSettings.ntcBackendPref = 1;
            else if (nb == "npu" || nb == "dml") cfg.initialSettings.ntcBackendPref = 2;
            else if (nb == "gpu32" || nb == "fp32") cfg.initialSettings.ntcBackendPref = 3;
        } else if (a == "--ntc-mip") {
            cfg.initialSettings.ntcTargetMip = std::clamp(std::atoi(nextArg().c_str()), 0, 2);
        } else if (a == "--ntc-tier") {
            std::string nt = nextArg();
            if (nt == "medium" || nt == "med") cfg.initialSettings.ntcBitrateTier = mnr::NtcBitrateTier::Medium;
            else if (nt == "high" || nt == "hq") cfg.initialSettings.ntcBitrateTier = mnr::NtcBitrateTier::High;
            else if (nt == "low" || nt == "compact") cfg.initialSettings.ntcBitrateTier = mnr::NtcBitrateTier::Low;
            else if (nt == "mixed" || nt == "moba") cfg.initialSettings.ntcBitrateTier = mnr::NtcBitrateTier::Mixed;
        } else if (a == "--ntc-inline-fast") {
            cfg.initialSettings.ntcInlineFast32 = true;
        } else if (a == "--tex-budget") {
            cfg.initialSettings.texBudgetMode = true;
        } else if (a == "--tex-split") {
            cfg.initialSettings.texSplitCompare = true;
            cfg.initialSettings.debugView = mnr::DebugViewMode::SplitCompare;
        }
        else if (a == "--weights-upscaler") cfg.upscalerWeightsPath = nextArg();
        else if (a == "--weights-mlp") cfg.inlineMlpWeightsPath = nextArg();
        else if (a == "--headless") cfg.headless = true;
        else if (a == "--loupe") cfg.initialSettings.enableLoupe = true;
        else if (a == "--no-shadows") cfg.initialSettings.enableShadows = false;
        else if (a == "--no-gtao") cfg.initialSettings.enableGtao = false;
        else if (a == "--gtao-half-res") cfg.initialSettings.gtaoHalfRes = true;
        else if (a == "--no-ibl") cfg.initialSettings.enableIbl = false;
        else if (a == "--no-translucency") cfg.initialSettings.enableTranslucency = false;
        else if (a == "--no-bloom") cfg.initialSettings.enableBloom = false;
        else if (a == "--taa") cfg.initialSettings.enableTaa = true;
        else if (a == "--gi-int8") cfg.initialSettings.giUseInt8Lightmap = true;
        else if (a == "--gi-grid-scale") {
            std::string gs = nextArg();
            if (gs == "high") cfg.initialSettings.giGridScaleMode = 0;
            else if (gs == "medium") cfg.initialSettings.giGridScaleMode = 1;
            else if (gs == "low") cfg.initialSettings.giGridScaleMode = 2;
        } else if (a == "--quality") {
            std::string q = nextArg();
            if (q == "low") mnr::ApplyMobileQualityPreset(cfg.initialSettings, mnr::MobileQualityPreset::Low);
            else if (q == "medium") mnr::ApplyMobileQualityPreset(cfg.initialSettings, mnr::MobileQualityPreset::Medium);
            else if (q == "high") mnr::ApplyMobileQualityPreset(cfg.initialSettings, mnr::MobileQualityPreset::High);
            else if (q == "ultra") mnr::ApplyMobileQualityPreset(cfg.initialSettings, mnr::MobileQualityPreset::Ultra);
        } else if (a == "--fps-cap") {
            cfg.initialSettings.targetFpsCap = std::max(0, std::atoi(nextArg().c_str()));
        }
        else if (a == "--gi") {
            std::string g = nextArg();
            if (g == "off") cfg.initialSettings.giMode = mnr::GiMode::Off;
            else if (g == "ambient") cfg.initialSettings.giMode = mnr::GiMode::AnalyticAmbient;
            else if (g == "neural") cfg.initialSettings.giMode = mnr::GiMode::NeuralGi;
        } else if (a == "--gi-backend") {
            std::string b = nextArg();
            if (b == "auto") cfg.initialSettings.giBackendPref = 0;
            else if (b == "gpu") cfg.initialSettings.giBackendPref = 1;
            else if (b == "dml") cfg.initialSettings.giBackendPref = 2;
            else if (b == "cpu") cfg.initialSettings.giBackendPref = 3;
            else if (b == "qnn") cfg.initialSettings.giBackendPref = 4;
            else if (b == "mtk") cfg.initialSettings.giBackendPref = 5;
            else if (b == "coreml") cfg.initialSettings.giBackendPref = 6;
            else if (b == "nnapi") cfg.initialSettings.giBackendPref = 7;
        } else if (a == "--gi-sync") {
            cfg.initialSettings.giAsyncPipelined = false;
        } else if (a == "--gi-split") {
            cfg.initialSettings.giShowBaselineSplit = true;
            cfg.initialSettings.debugView = mnr::DebugViewMode::SplitCompare;
        } else if (a == "--no-fp16") {
            cfg.initialSettings.useFp16Hint = false;
        } else if (a == "--tod") {
            cfg.initialSettings.enableTod = true;
        } else if (a == "--tod-hour") {
            cfg.initialSettings.enableTod = true;
            cfg.initialSettings.todHour = static_cast<float>(std::atof(nextArg().c_str()));
        } else if (a == "--tod-jump") {
            // Format: frame:hour[,frame:hour,...], e.g. 10:19.5 or 8:19.5,16:6.5
            std::string spec = nextArg();
            size_t pos = 0;
            while (pos < spec.size()) {
                size_t comma = spec.find(',', pos);
                std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
                unsigned int jf = 0;
                float jh = 12.0f;
                if (std::sscanf(tok.c_str(), "%u:%f", &jf, &jh) == 2) {
                    todJumps.push_back({jf, jh});
                }
                if (comma == std::string::npos) break;
                pos = comma + 1;
            }
        } else if (a == "--tod-auto") {
            cfg.initialSettings.enableTod = true;
            cfg.initialSettings.todAutoAdvance = true;
        }
        else if (a == "--no-vsync") cfg.vsync = false;
        else if (a == "--frames") {
            std::string fs = nextArg();
            uint32_t fv = 0;
            if (!parseStrictU32(fs, fv) || fv == 0) {
                MNR_LOG_ERROR("Invalid --frames '%s' (expected positive integer)", fs.c_str());
                return 1;
            }
            maxFrames = fv;
            hasExplicitFrames = true;
        }
        else if (a == "--benchmark") benchmarkDir = nextArg();
        else if (a == "--dump-dataset") dumpDatasetDir = nextArg();
        else if (a == "--export-gi-layout") exportGiLayoutPath = nextArg();
        else if (a == "--screenshot") screenshotPath = nextArg();
        else if (a == "--cam") {
            // Optional research viewpoint override: tx,ty,tz,dist,yawDeg,pitchDeg
            std::string s = nextArg();
            float vals[6] = {0, 0, 0, 6, 0, 0};
            char trailing;
            if (std::sscanf(s.c_str(), "%f,%f,%f,%f,%f,%f %c",
                            &vals[0], &vals[1], &vals[2], &vals[3], &vals[4], &vals[5], &trailing) != 6 ||
                vals[3] <= 0.05f) {
                MNR_LOG_ERROR("Invalid --cam: expected tx,ty,tz,dist,yaw,pitch with dist > 0.05");
                return 1;
            }
            for (float v : vals) if (!std::isfinite(v)) return 1;
            hasCustomCam = true;
            camTarget = {vals[0], vals[1], vals[2]};
            camDist = vals[3];
            camYaw = vals[4];
            camPitch = vals[5];
        }
        else if (a == "--mode") {
            std::string m = nextArg();
            if (m == "off") cfg.initialSettings.neuralMode = mnr::NeuralMode::Off;
            else if (m == "upscale") cfg.initialSettings.neuralMode = mnr::NeuralMode::TemporalUpscale;
            else if (m == "mlp") cfg.initialSettings.neuralMode = mnr::NeuralMode::InlineMaterialMlp;
        } else if (a == "--view") {
            std::string v = nextArg();
            if (v == "final") cfg.initialSettings.debugView = mnr::DebugViewMode::FinalComposite;
            else if (v == "split") cfg.initialSettings.debugView = mnr::DebugViewMode::SplitCompare;
            else if (v == "lowres") cfg.initialSettings.debugView = mnr::DebugViewMode::SceneColorLowRes;
            else if (v == "albedo") cfg.initialSettings.debugView = mnr::DebugViewMode::Albedo;
            else if (v == "normal") cfg.initialSettings.debugView = mnr::DebugViewMode::WorldNormal;
            else if (v == "roughness") cfg.initialSettings.debugView = mnr::DebugViewMode::Roughness;
            else if (v == "motion") cfg.initialSettings.debugView = mnr::DebugViewMode::MotionVectors;
            else if (v == "depth") cfg.initialSettings.debugView = mnr::DebugViewMode::Depth;
            else if (v == "error") cfg.initialSettings.debugView = mnr::DebugViewMode::ErrorHeatmap;
            else if (v == "gi") cfg.initialSettings.debugView = mnr::DebugViewMode::IndirectGiOnly;
            else if (v == "ao") cfg.initialSettings.debugView = mnr::DebugViewMode::AmbientOcclusion;
            else if (v == "ibl") cfg.initialSettings.debugView = mnr::DebugViewMode::SpecularIbl;
            else if (v == "texerr") cfg.initialSettings.debugView = mnr::DebugViewMode::CompressionError;
        } else {
            MNR_LOG_ERROR("Unknown CLI option '%s'. Run --help for valid arguments.", a.c_str());
            return 1;
        }
    }

    const bool lab = cfg.initialSettings.scenePreset == mnr::ScenePreset::DynamicGiLab;
    if (!cfg.labDumpDir.empty()) {
        if (!lab || !mnr::LabCapture::BeginRun(cfg.labDumpDir)) {
            MNR_LOG_ERROR("--lab-dump requires --scene gilab and a writable capture directory.");
            return 1;
        }
        if (runLabSelfTest || !exportGiLayoutPath.empty() || !cfg.gltfPath.empty()) {
            MNR_LOG_ERROR("--lab-dump is incompatible with self-test, --gltf or layout export.");
            return 1;
        }
    } else if (!cfg.labCaptureFrames.empty()) {
        MNR_LOG_ERROR("--lab-capture requires --lab-dump.");
        return 1;
    }
    if (!cfg.labSnapshotPath.empty()) {
        if (!lab || hasLabScript || runLabSelfTest || !exportGiLayoutPath.empty() || !cfg.gltfPath.empty()) {
            MNR_LOG_ERROR("--lab-snapshot requires --scene gilab without a case/seed/frame, self-test, glTF or layout export.");
            return 1;
        }
        // The same cold pose can be timed repeatedly but only published once.
        cfg.labFixedSingleFrame = !cfg.labDumpDir.empty();
    }
    if (cfg.labTransportMode != mnr::LabTransportMode::Off || cfg.labTransportDetail) {
        if (!lab || cfg.labSnapshotPath.empty()) {
            MNR_LOG_ERROR("--lab-transport requires --scene gilab and a valid --lab-snapshot.");
            return 1;
        }
        if (cfg.labTransportDetail && cfg.labTransportMode == mnr::LabTransportMode::Off) {
            MNR_LOG_ERROR("--lab-transport-detail requires --lab-transport inputs|b3.");
            return 1;
        }
    }
    if (!cfg.labPerfCsvPath.empty() && (!lab || !cfg.labDumpDir.empty())) {
        MNR_LOG_ERROR("--lab-perf-csv requires --scene gilab and cannot be combined with --lab-dump.");
        return 1;
    }
    if (runLabSelfTest) {
        std::string report;
        bool ok = mnr::RunDynamicGiLabCpuSelfTest(&report);
        std::printf("%s", report.c_str());
        return ok ? 0 : 1;
    }

    if (hasZeroDimRequest && (cfg.initialSettings.scenePreset == mnr::ScenePreset::DynamicGiLab ||
                              !cfg.labDumpDir.empty())) {
        MNR_LOG_ERROR("DynamicGI_Lab requires strictly positive --width and --height (>= 1).");
        return 1;
    }

    if (cfg.labFixedSingleFrame) {
        if (hasExplicitFrames && maxFrames != 1) {
            MNR_LOG_ERROR("A fixed Lab capture requires --frames 1 (got --frames %u).", maxFrames);
            return 1;
        }
        maxFrames = 1;
    }

    if (cfg.headless && maxFrames == 0) {
        maxFrames = benchmarkDir.empty() ? 16 : 120;
    }

    GLFWwindow* window = nullptr;
    DesktopInputState input{};
    if (!cfg.headless) {
        if (!glfwInit()) {
            MNR_LOG_ERROR("glfwInit failed.");
            return 1;
        }
#if defined(_WIN32)
        // Must be called BEFORE creating the top-level window so Windows 10/11 TSF
        // (e.g. Microsoft Pinyin) never attaches an IME context to this UI thread.
        ImmDisableIME(0);
#endif
        glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
        glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_TRUE);
        window = glfwCreateWindow(static_cast<int>(cfg.width), static_cast<int>(cfg.height),
                                  "Mobile Neural Renderer (Vulkan Desktop / Mobile Testbed)", nullptr, nullptr);
        if (!window) {
            MNR_LOG_ERROR("glfwCreateWindow failed.");
            glfwTerminate();
            return 1;
        }
        DisableWindowIme(window);

        // Register GLFW callbacks BEFORE RendererApp::Initialize() so ImGui_ImplGlfw_InitForVulkan(..., true)
        // chains cleanly to them instead of having its own mouse/key callbacks overwritten!
        glfwSetWindowUserPointer(window, &input);
        glfwSetFramebufferSizeCallback(window, [](GLFWwindow* w, int width, int height) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (st && st->app && width > 0 && height > 0) {
                st->app->OnWindowResized(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
            }
        });
        glfwSetWindowFocusCallback(window, [](GLFWwindow* w, int focused) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (focused) {
                DisableWindowIme(w);
            } else if (st) {
                st->leftDragging = st->rightDragging = st->middleDragging = false;
                SetViewportCursorCapture(w, st, false);
            }
        });
        glfwSetMouseButtonCallback(window, [](GLFWwindow* w, int button, int action, int /*mods*/) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app) return;
            if (action == GLFW_RELEASE) {
                if (button == GLFW_MOUSE_BUTTON_LEFT) st->leftDragging = false;
                if (button == GLFW_MOUSE_BUTTON_RIGHT) {
                    st->rightDragging = false;
                    SetViewportCursorCapture(w, st, false);
                }
                if (button == GLFW_MOUSE_BUTTON_MIDDLE) st->middleDragging = false;
                return;
            }
            if (!st->cursorCaptured && st->app->GetUi().WantCaptureMouse()) {
                return;
            }
            // Release any stale ImGui window/input focus on RMB/LMB/MMB viewport press
            st->app->GetUi().ClearFocus();
            if (button == GLFW_MOUSE_BUTTON_LEFT) st->leftDragging = true;
            if (button == GLFW_MOUSE_BUTTON_RIGHT) {
                st->rightDragging = true;
                SetViewportCursorCapture(w, st, true);
            }
            if (button == GLFW_MOUSE_BUTTON_MIDDLE) st->middleDragging = true;
            glfwGetCursorPos(w, &st->lastX, &st->lastY);
        });
        glfwSetCursorPosCallback(window, [](GLFWwindow* w, double x, double y) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app) return;
            if (st->skipNextCursorDelta) {
                st->lastX = x;
                st->lastY = y;
                st->skipNextCursorDelta = false;
                return;
            }
            double dx = x - st->lastX;
            double dy = y - st->lastY;
            st->lastX = x;
            st->lastY = y;

            const bool anyDrag = st->leftDragging || st->rightDragging || st->middleDragging;
            if (!anyDrag && st->app->GetUi().WantCaptureMouse()) {
                return;
            }
            if (!anyDrag && st->app->GetSettings().enableLoupe && st->app->GetSettings().loupeFollowMouse) {
                int winW = 1, winH = 1;
                glfwGetWindowSize(w, &winW, &winH);
                if (winW > 0 && winH > 0) {
                    st->app->GetSettings().loupeCenterUv = {
                        static_cast<float>(x / static_cast<double>(winW)),
                        static_cast<float>(y / static_cast<double>(winH))
                    };
                }
            }

            const bool altHeld = (glfwGetKey(w, GLFW_KEY_LEFT_ALT) == GLFW_PRESS) ||
                                 (glfwGetKey(w, GLFW_KEY_RIGHT_ALT) == GLFW_PRESS);
            const float sens = 0.20f;

            // Unreal Engine Viewport controls:
            // - RMB drag: in-place Free-Look (+dx looks right, -dy looks up)
            // - Alt + LMB drag (or LMB in Orbit mode): UE Orbit around focus pivot
            // - Alt + RMB drag: UE Smooth Dolly/Zoom around focus pivot
            // - Plain LMB drag in UEFreeFly mode: in-place Free-Look (consistent direction with RMB)
            // - MMB drag (or LMB+RMB chord): Pan
            if (st->middleDragging || (st->leftDragging && st->rightDragging)) {
                st->app->GetCamera().Pan(static_cast<float>(dx), static_cast<float>(dy));
            } else if (st->rightDragging) {
                if (altHeld) {
                    st->app->GetCamera().Dolly(static_cast<float>((dx + dy) * 0.03), true);
                } else {
                    st->app->GetCamera().RotateLook(static_cast<float>(dx * sens), static_cast<float>(-dy * sens));
                }
            } else if (st->leftDragging) {
                if (altHeld || st->app->GetSettings().cameraMode == mnr::CameraMode::Orbit) {
                    st->app->GetCamera().Orbit(static_cast<float>(dx * sens), static_cast<float>(-dy * sens));
                } else {
                    st->app->GetCamera().RotateLook(static_cast<float>(dx * sens), static_cast<float>(-dy * sens));
                }
            }
        });
        glfwSetScrollCallback(window, [](GLFWwindow* w, double /*xoff*/, double yoff) {
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app) return;
            if (!st->rightDragging && st->app->GetUi().WantCaptureMouse()) return;
            if (st->rightDragging) {
                // UE5 convention: RMB + Scroll Wheel adjusts camera fly speed
                st->app->GetCamera().AdjustFlySpeed(static_cast<float>(yoff));
            } else {
                bool orbitMode = (st->app->GetSettings().cameraMode == mnr::CameraMode::Orbit);
                st->app->GetCamera().Dolly(static_cast<float>(yoff), orbitMode);
            }
        });
        glfwSetKeyCallback(window, [](GLFWwindow* w, int key, int /*scancode*/, int action, int /*mods*/) {
            if (action != GLFW_PRESS) return;
            auto* st = static_cast<DesktopInputState*>(glfwGetWindowUserPointer(w));
            if (!st || !st->app || st->app->GetUi().WantTextInput()) return;
            if (key == GLFW_KEY_V) {
                auto& dv = st->app->GetSettings().debugView;
                dv = (dv == mnr::DebugViewMode::SplitCompare)
                         ? mnr::DebugViewMode::FinalComposite
                         : mnr::DebugViewMode::SplitCompare;
            } else if (key == GLFW_KEY_Z) {
                st->app->GetSettings().enableLoupe = !st->app->GetSettings().enableLoupe;
            } else if (key == GLFW_KEY_H) {
                st->app->GetSettings().showImGui = !st->app->GetSettings().showImGui;
            } else if (key == GLFW_KEY_F) {
                st->app->GetSettings().requestCameraReset = true;
            } else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_5) {
                auto& s = st->app->GetSettings();
                s.scenePreset = static_cast<mnr::ScenePreset>(key - GLFW_KEY_1);
                s.requestSceneSwitch = true;
            } else if (key == GLFW_KEY_6) {
                auto& s = st->app->GetSettings();
                s.scenePreset = mnr::ScenePreset::DynamicGiLab;
                s.requestSceneSwitch = true;
            }
        });

        int fbW = 0, fbH = 0;
        glfwGetFramebufferSize(window, &fbW, &fbH);
        if (fbW > 0 && fbH > 0) {
            cfg.width = static_cast<uint32_t>(fbW);
            cfg.height = static_cast<uint32_t>(fbH);
        }

        uint32_t extCount = 0;
        const char** exts = glfwGetRequiredInstanceExtensions(&extCount);
        for (uint32_t i = 0; i < extCount; ++i) {
            cfg.extraPlatformExtensions.push_back(exts[i]);
        }
        cfg.createVulkanSurfaceFn = mnr::rhi::CreateGlfwVulkanSurfaceCallback(window);
        cfg.nativeWindowHandle = window;
    }

    mnr::RendererApp app;
    if (!app.Initialize(cfg)) {
        MNR_LOG_ERROR("RendererApp initialization failed.");
        if (window) { glfwDestroyWindow(window); glfwTerminate(); }
        return 1;
    }
    input.app = &app;
    if (hasCustomCam) {
        app.GetLabControls().hasCustomCamOverride = true;
        app.GetLabControls().lockCamera = false;
        app.GetCamera().SetTarget(camTarget, camDist, camYaw, camPitch);
    }

    if (!exportGiLayoutPath.empty()) {
        bool ok = app.GetScene().ExportGiLayoutJson(exportGiLayoutPath);
        app.Shutdown();
        if (window) { glfwDestroyWindow(window); glfwTerminate(); }
        return ok ? 0 : 1;
    }

    if (!benchmarkDir.empty()) {
        app.StartBenchmark(maxFrames > 0 ? maxFrames : 120, benchmarkDir);
    }

    auto nextFrameDeadline = std::chrono::steady_clock::now();
    bool hasFrameDeadline = false;
    uint32_t renderedFrames = 0;
    while (true) {
        if (window) {
            const int fpsCap = app.GetSettings().targetFpsCap;
            if (fpsCap > 0) {
                const auto framePeriod = std::chrono::microseconds(1000000 / fpsCap);
                auto now = std::chrono::steady_clock::now();
                if (!hasFrameDeadline) {
                    nextFrameDeadline = now;
                    hasFrameDeadline = true;
                }
                while (now < nextFrameDeadline) {
                    const auto remUs = std::chrono::duration_cast<std::chrono::microseconds>(nextFrameDeadline - now).count();
                    if (remUs > 1500) {
                        glfwWaitEventsTimeout(static_cast<double>(remUs - 1000) * 1e-6);
                    } else {
                        glfwPollEvents();
                        std::this_thread::yield();
                    }
                    if (glfwWindowShouldClose(window) || glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) {
                        break;
                    }
                    if (app.GetSettings().targetFpsCap <= 0) {
                        break;
                    }
                    now = std::chrono::steady_clock::now();
                }
                nextFrameDeadline = (now > nextFrameDeadline + framePeriod)
                                        ? (now + framePeriod)
                                        : (nextFrameDeadline + framePeriod);
            } else {
                hasFrameDeadline = false;
            }

            glfwPollEvents();
            if (glfwWindowShouldClose(window)) break;
            if (glfwGetKey(window, GLFW_KEY_ESCAPE) == GLFW_PRESS) break;

            const bool viewportDragging = input.leftDragging || input.rightDragging || input.middleDragging;
            if (viewportDragging || !app.GetUi().WantTextInput()) {
                float f = (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS ? 1.0f : 0.0f) -
                          (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS ? 1.0f : 0.0f);
                float r = (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS ? 1.0f : 0.0f) -
                          (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS ? 1.0f : 0.0f);
                float u = (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS ? 1.0f : 0.0f) -
                          (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS ? 1.0f : 0.0f);
                bool boost = (glfwGetKey(window, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS) ||
                             (glfwGetKey(window, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS);
                if (f != 0.0f || r != 0.0f || u != 0.0f) {
                    app.GetCamera().FlyMove(f, r, u, app.GetLastDeltaSeconds(), boost);
                }
            }
        }

        for (const auto& j : todJumps) {
            if (j.frame == renderedFrames) {
                app.GetSettings().enableTod = true;
                app.GetSettings().todAutoAdvance = false;
                app.GetSettings().todHour = j.hour;
                MNR_LOG_INFO("Applied scheduled --tod-jump at frame %u -> %.2fh", renderedFrames, j.hour);
            }
        }

        app.RenderFrame();
        if (app.HasRenderError() || app.HasLabCaptureError()) break;
        ++renderedFrames;

        if (!benchmarkDir.empty() && app.IsBenchmarkFinished()) break;
        if (maxFrames > 0 && renderedFrames >= maxFrames) break;
    }

    bool exitOk = !app.HasRenderError() && !app.HasLabCaptureError() && !app.HasLabPerfError();
    if (exitOk && !cfg.labDumpDir.empty()) {
        if (maxFrames && renderedFrames != maxFrames) exitOk = false;
        else if (!app.FinalizeLabCapture()) {
            exitOk = false;
        }
    }
    if (exitOk && !cfg.labPerfCsvPath.empty()) {
        if (!app.FlushLabPerfCsv()) {
            exitOk = false;
        }
    }
    if (exitOk && !dumpDatasetDir.empty()) {
        if (!app.DumpDataset(dumpDatasetDir)) {
            exitOk = false;
        }
    }
    if (exitOk && !screenshotPath.empty()) {
        if (!app.SaveScreenshot(screenshotPath)) {
            exitOk = false;
        }
    }

    app.Shutdown();
    if (window) {
        glfwDestroyWindow(window);
        glfwTerminate();
    }
    return exitOk ? 0 : 1;
}
