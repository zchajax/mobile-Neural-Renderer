#include "app/CoreOptions.h"
#include "app/ModuleRegistry.h"
#include "core/FileSystem.h"
#include "neural/ModelBundle.h"
#include "neural/NeuralExecutor.h"
#include "render_graph/DebugViewRegistry.h"
#include "render_graph/RenderGraph.h"
#include "rhi/ShaderReflection.h"
#include "scene/SceneFactory.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <sstream>

namespace mnr {

namespace {

bool IsSafeAndroidLocalFilename(const std::string& name, const char* requiredSuffix) {
    constexpr const char* kAllowed = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-";
    const size_t suffixLen = std::char_traits<char>::length(requiredSuffix);
    if (name.empty() || name.size() > 96 || name.front() == '.') return false;
    if (name.find_first_not_of(kAllowed) != std::string::npos) return false;
    if (name.size() <= suffixLen) return false;
    return name.compare(name.size() - suffixLen, suffixLen, requiredSuffix) == 0;
}

bool ParseCameraTuple(const std::string& raw, LaunchCameraOverride& out, std::string& err) {
    if (raw.empty() || raw.back() == ',') {
        err = "expected tx,ty,tz,dist,yaw,pitch with dist > 0.05";
        return false;
    }
    float vals[6]{};
    size_t pos = 0;
    for (int idx = 0; idx < 6; ++idx) {
        size_t comma = raw.find(',', pos);
        if (idx < 5 && comma == std::string::npos) {
            err = "expected 6 comma-separated floats (tx,ty,tz,dist,yaw,pitch)";
            return false;
        }
        if (idx == 5 && comma != std::string::npos) {
            err = "expected exactly 6 comma-separated floats (tx,ty,tz,dist,yaw,pitch)";
            return false;
        }
        const std::string tok = (comma == std::string::npos) ? raw.substr(pos) : raw.substr(pos, comma - pos);
        if (!OptionRegistry::ParseFloat(tok, vals[idx])) {
            err = "invalid float token '" + tok + "' in camera tuple";
            return false;
        }
        pos = comma + 1;
    }
    if (vals[3] <= 0.05f) {
        err = "camera distance must be > 0.05";
        return false;
    }
    out.hasCustomCam = true;
    out.target = {vals[0], vals[1], vals[2]};
    out.dist = vals[3];
    out.yaw = vals[4];
    out.pitch = vals[5];
    return true;
}

} // namespace

void RegisterRuntimeOptions(OptionRegistry& reg, RenderSettings& s, LabControls& lab) {
    // --- Quality Preset & Scene (registered FIRST for deterministic Android Intent precedence) ---
    reg.AddAction(
        "Render", "render.quality",
        [&s](const std::string& raw, std::string& err) -> bool {
            if (raw == "low") ApplyMobileQualityPreset(s, MobileQualityPreset::Low);
            else if (raw == "medium") ApplyMobileQualityPreset(s, MobileQualityPreset::Medium);
            else if (raw == "high") ApplyMobileQualityPreset(s, MobileQualityPreset::High);
            else if (raw == "ultra") ApplyMobileQualityPreset(s, MobileQualityPreset::Ultra);
            else {
                err = "valid values: low, medium, high, ultra";
                return false;
            }
            return true;
        },
        "Apply mobile scalability preset (low|medium|high|ultra)", "--quality", "quality");

    reg.AddEnum<ScenePreset>(
        "Scene", "scene.preset", &s.scenePreset,
        {
            {"nss", ScenePreset::SubPixelStress_NSS},
            {"cornell", ScenePreset::CornellBox_GI},
            {"sponza", ScenePreset::SponzaAtrium_MultiLight},
            {"materials", ScenePreset::MaterialGallery_NTC},
            {"texlab", ScenePreset::TextureCompressionLab},
            {"gilab", ScenePreset::DynamicGiLab},
        },
        "Built-in benchmark scene (nss|cornell|sponza|materials|texlab|gilab)", "--scene", "scene");

    // --- Core Render / Post / Display ---
    reg.AddFloat("Render", "render.scale", &s.renderScale, 0.25f, 1.0f, true,
                 "Internal render scale [0.25..1.0]", "--scale", "scale");
    reg.AddInt("Render", "render.fps_cap", &s.targetFpsCap, 0, 240, false,
               "Target frame-rate cap (0=uncapped/VSync, 1..240)", "--fps-cap", "fps_cap");
    reg.AddBool("Render", "render.fp16", &s.useFp16Hint,
                "Enable FP16 GPU compute shader permutations", "--no-fp16", "fp16", true, false);
    reg.AddBool("Render", "render.shadows", &s.enableShadows,
                "Enable directional shadow map", "--no-shadows", "shadows", true, false);
    reg.AddInt("Render", "render.shadow_res", &s.shadowResolution, 512, 2048, true,
               "Shadow map resolution [512..2048]");
    reg.AddBool("Render", "render.translucency", &s.enableTranslucency,
                "Enable translucent glass/alpha pass", "--no-translucency", "", true, false);
    reg.AddBool("Render", "render.taa", &s.enableTaa,
                "Enable standalone Mobile TAA", "--taa", "taa", true, true);
    reg.AddBool("Render", "render.jitter", &s.enableJitter,
                "Enable Halton camera subpixel jitter");
    reg.AddBool("Render", "render.animate", &s.animateScene,
                "Animate dynamic objects in benchmark scenes");

    reg.AddBool("Post", "post.enable", &s.enablePostProcess, "Enable post-processing");
    reg.AddBool("Post", "post.bloom", &s.enableBloom,
                "Enable quarter-res bloom", "--no-bloom", "", true, false);
    reg.AddFloat("Post", "post.bloom_threshold", &s.bloomThreshold, 0.0f, 16.0f, true, "Bloom threshold");
    reg.AddFloat("Post", "post.bloom_intensity", &s.bloomIntensity, 0.0f, 4.0f, true, "Bloom intensity");
    reg.AddFloat("Post", "post.exposure", &s.exposure, 0.05f, 16.0f, true, "Exposure multiplier");
    reg.AddBool("Post", "post.vignette", &s.enableVignette, "Enable vignette");
    reg.AddEnum<TonemapMode>(
        "Post", "post.tonemap", &s.tonemapMode,
        {
            {"aces", TonemapMode::ACES},
            {"neutral", TonemapMode::Neutral},
            {"reinhard", TonemapMode::Reinhard},
            {"none", TonemapMode::None},
        },
        "Tonemapper (aces|neutral|reinhard|none)");

    // --- GTAO & IBL ---
    reg.AddBool("GTAO", "gtao.enable", &s.enableGtao,
                "Enable Mobile Horizon-Based GTAO", "--no-gtao", "", true, false);
    reg.AddBool("GTAO", "gtao.half_res", &s.gtaoHalfRes,
                "Run Mobile Half-Res GTAO with bilateral upsample", "--gtao-half-res", "gtao_half_res", true, true);
    reg.AddFloat("GTAO", "gtao.radius", &s.gtaoRadius, 0.05f, 5.0f, true, "GTAO world radius (m)");
    reg.AddFloat("GTAO", "gtao.intensity", &s.gtaoIntensity, 0.0f, 4.0f, true, "GTAO intensity exponent");

    reg.AddBool("IBL", "ibl.enable", &s.enableIbl,
                "Enable Mobile Split-Sum Specular IBL", "--no-ibl", "", true, false);
    reg.AddFloat("IBL", "ibl.intensity", &s.iblIntensity, 0.0f, 4.0f, true, "IBL specular intensity");

    // --- Time of Day ---
    reg.AddBool("TOD", "tod.enable", &s.enableTod,
                "Enable dynamic Time-Of-Day lighting", "--tod", "", true, true);
    reg.AddAction(
        "TOD", "tod.hour",
        [&s](const std::string& raw, std::string& err) -> bool {
            float h = 10.2f;
            if (!OptionRegistry::ParseFloat(raw, h)) {
                err = "expected finite solar hour";
                return false;
            }
            s.enableTod = true;
            s.todHour = std::clamp(h, 5.0f, 20.0f);
            return true;
        },
        "Enable TOD at exact solar hour [5.0..20.0]", "--tod-hour", "tod_hour");
    reg.AddAction(
        "TOD", "tod.auto",
        [&s](const std::string& raw, std::string& err) -> bool {
            bool on = true;
            if (!OptionRegistry::ParseBool(raw, on)) {
                err = "expected boolean";
                return false;
            }
            s.todAutoAdvance = on;
            if (on) s.enableTod = true;
            return true;
        },
        "Enable automatic Time-Of-Day progression", "--tod-auto", "", true, "true");

    // --- Neural GI ---
    reg.AddEnum<GiMode>(
        "NeuralGI", "gi.mode", &s.giMode,
        {
            {"off", GiMode::Off},
            {"ambient", GiMode::AnalyticAmbient},
            {"neural", GiMode::NeuralGi},
        },
        "GI mode (off|ambient|neural)", "--gi", "gi");
    reg.AddEnumInt(
        "NeuralGI", "gi.backend", &s.giBackendPref,
        {
            {"auto", 0}, {"gpu", 1}, {"dml", 2}, {"cpu", 3},
            {"qnn", 4}, {"mtk", 5}, {"coreml", 6}, {"nnapi", 7},
        },
        "Neural GI runtime backend (auto|gpu|dml|cpu|qnn|mtk|coreml|nnapi)", "--gi-backend", "gi_backend");
    reg.AddEnumInt(
        "NeuralGI", "gi.grid_scale", &s.giGridScaleMode,
        {{"high", 0}, {"medium", 1}, {"low", 2}},
        "Neural GI coarse grid scale (high|medium|low)", "--gi-grid-scale", "gi_grid_scale");
    reg.AddBool("NeuralGI", "gi.int8_lightmap", &s.giUseInt8Lightmap,
                "Compress UV2 Lightmap to per-channel INT8", "--gi-int8", "gi_int8", true, true);
    reg.AddBool("NeuralGI", "gi.async", &s.giAsyncPipelined,
                "Async pipelined NPU/GPU execution (false = 0-frame sync)", "--gi-sync", "", true, false);
    reg.AddFloat("NeuralGI", "gi.intensity", &s.giIntensity, 0.0f, 4.0f, true, "Indirect GI intensity");
    reg.AddAction(
        "NeuralGI", "gi.split",
        [&s](const std::string& raw, std::string& err) -> bool {
            bool on = true;
            if (!OptionRegistry::ParseBool(raw, on)) {
                err = "expected boolean";
                return false;
            }
            s.giShowBaselineSplit = on;
            if (on) s.debugView = DebugViewMode::SplitCompare;
            return true;
        },
        "A/B split compares Direct vs Neural GI", "--gi-split", "", true, "true");

    // --- TexLab / Mobile NTC ---
    reg.AddEnum<TextureCompressionMode>(
        "TexLab", "tex.mode", &s.texCompressionMode,
        {
            {"raw", TextureCompressionMode::Uncompressed},
            {"uncompressed", TextureCompressionMode::Uncompressed},
            {"astc4x4", TextureCompressionMode::Astc4x4},
            {"astc6x6", TextureCompressionMode::Astc6x6},
            {"astc8x8", TextureCompressionMode::Astc8x8},
            {"ntc", TextureCompressionMode::NtcStreaming},
            {"ntc_streaming", TextureCompressionMode::NtcStreaming},
            {"ntc_transcode", TextureCompressionMode::NtcTranscode},
            {"transcode", TextureCompressionMode::NtcTranscode},
            {"ntc_inline", TextureCompressionMode::NtcInline},
            {"inline", TextureCompressionMode::NtcInline},
        },
        "TexLab PBR compression mode (raw|astc4x4|astc6x6|astc8x8|ntc|ntc_transcode|ntc_inline)",
        "--tex-mode", "tex_mode");
    reg.AddEnumInt(
        "TexLab", "ntc.backend", &s.ntcBackendPref,
        {
            {"auto", 0}, {"gpu", 1}, {"fp16", 1},
            {"npu", 2}, {"dml", 2}, {"nnapi", 2},
            {"gpu32", 3}, {"fp32", 3},
        },
        "Mobile NTC decoder backend (auto|gpu|npu|gpu32)", "--ntc-backend", "ntc_backend");
    reg.AddInt("TexLab", "ntc.mip", &s.ntcTargetMip, 0, 2, true,
               "Unified .mntc device-tier mip cap (0=1024, 1=512, 2=256)", "--ntc-mip", "ntc_mip");
    reg.AddEnum<NtcBitrateTier>(
        "TexLab", "ntc.tier", &s.ntcBitrateTier,
        {
            {"medium", NtcBitrateTier::Medium}, {"med", NtcBitrateTier::Medium},
            {"high", NtcBitrateTier::High},     {"hq", NtcBitrateTier::High},
            {"low", NtcBitrateTier::Low},       {"compact", NtcBitrateTier::Low},
            {"mixed", NtcBitrateTier::Mixed},   {"moba", NtcBitrateTier::Mixed},
        },
        "NTC per-asset bitrate tier (medium|high|low|mixed)", "--ntc-tier", "ntc_tier");
    reg.AddBool("TexLab", "ntc.inline_fast", &s.ntcInlineFast32,
                "Use distilled Fast 32-wide MLP in NTC-Inline", "--ntc-inline-fast", "ntc_inline_fast", true, true);
    reg.AddBool("TexLab", "tex.budget", &s.texBudgetMode,
                "Production Budget Mode (zero-residual VRAM)", "--tex-budget", "tex_budget", true, true);
    reg.AddAction(
        "TexLab", "tex.split",
        [&s](const std::string& raw, std::string& err) -> bool {
            bool on = true;
            if (!OptionRegistry::ParseBool(raw, on)) {
                err = "expected boolean";
                return false;
            }
            s.texSplitCompare = on;
            if (on) s.debugView = DebugViewMode::SplitCompare;
            return true;
        },
        "A/B split compares Raw vs Compressed PBR in TexLab", "--tex-split", "split", true, "true");

    // --- Neural Upscale / Inline MLP & Debug Inspector ---
    reg.AddEnum<NeuralMode>(
        "Neural", "neural.mode", &s.neuralMode,
        {
            {"off", NeuralMode::Off},
            {"upscale", NeuralMode::TemporalUpscale},
            {"mlp", NeuralMode::InlineMaterialMlp},
        },
        "Neural upscale/post mode (off|upscale|mlp)", "--mode", "mode");
    reg.AddFloat("Neural", "neural.strength", &s.neuralStrength, 0.0f, 2.0f, true, "Neural pass blend strength");
    reg.AddFloat("Neural", "neural.temporal_blend", &s.temporalBlend, 0.0f, 0.99f, true, "Temporal history blend");

    reg.AddEnum<DebugViewMode>(
        "Debug", "debug.view", &s.debugView,
        {
            {"final", DebugViewMode::FinalComposite},
            {"split", DebugViewMode::SplitCompare},
            {"lowres", DebugViewMode::SceneColorLowRes},
            {"albedo", DebugViewMode::Albedo},
            {"normal", DebugViewMode::WorldNormal},
            {"roughness", DebugViewMode::Roughness},
            {"motion", DebugViewMode::MotionVectors},
            {"depth", DebugViewMode::Depth},
            {"error", DebugViewMode::ErrorHeatmap},
            {"gi", DebugViewMode::IndirectGiOnly},
            {"ao", DebugViewMode::AmbientOcclusion},
            {"ibl", DebugViewMode::SpecularIbl},
            {"texerr", DebugViewMode::CompressionError},
        },
        "Viewport debug view (final|split|lowres|albedo|normal|roughness|motion|depth|error|gi|ao|ibl|texerr)",
        "--view", "view");
    reg.AddBool("Debug", "debug.loupe", &s.enableLoupe,
                "Enable 4x Twin Same-Pixel Magnifier Loupe", "--loupe", "loupe", true, true);
    reg.AddFloat("Debug", "debug.split_pos", &s.splitPosition, 0.0f, 1.0f, true, "A/B split divider X [0..1]");
    reg.AddBool("UI", "ui.show", &s.showImGui, "Show ImGui research overlay", "", "show_ui");

    // --- DynamicGI_Lab Runtime Controls ---
    reg.AddBool("DynamicGI_Lab", "lab.calibrate", &lab.calibrateMode,
                "Enforce calibrated pure-Lambert lighting switches", "--lab-calibrate", "lab_calibrate", true, true);
    reg.AddAction(
        "DynamicGI_Lab", "lab.solver",
        [&lab](const std::string& raw, std::string& err) -> bool {
            LabSolverMode sm = LabSolverMode::None;
            if (!ParseLabSolverName(raw, sm)) {
                err = "unknown lab solver '" + raw + "' (valid: none, b3, n3_gnn)";
                return false;
            }
            lab.solver = sm;
            return true;
        },
        "DynamicGI_Lab GI solver (none|b3|n3_gnn)", "--lab-solver", "lab_solver");
    reg.AddAction(
        "DynamicGI_Lab", "lab.inspect",
        [&lab](const std::string& raw, std::string& err) -> bool {
            LabInspectMode im = LabInspectMode::LitFinal;
            if (!ParseLabInspectName(raw, im)) {
                err = "unknown lab inspect mode '" + raw + "' (valid: final, direct, indirect, id, normal, depth, albedo, split, dir)";
                return false;
            }
            lab.inspectMode = im;
            return true;
        },
        "DynamicGI_Lab inspect mode (final|direct|indirect|id|normal|depth|albedo|split|dir)", "--lab-inspect", "lab_inspect");
    reg.AddUInt32("DynamicGI_Lab", "lab.gi_anchors", &lab.giAnchorCount, 16u, 256u,
                  "DynamicGI_Lab live surface anchor count [16..256]", "--lab-gi-anchors", "lab_gi_anchors");
    reg.AddBool("DynamicGI_Lab", "lab.gi_detail", &lab.giDetailTimings,
                "Emit per-stage GPU timestamps inside LabGiSolverPass", "--lab-gi-detail", "lab_gi_detail", true, true);
    reg.AddBool("DynamicGI_Lab", "lab.glossy", &lab.glossyIndirect,
                "Enable real-time SG glossy indirect reflection from Neural L1-SH", "--lab-glossy", "lab_glossy", true, true);
    reg.AddFloat("DynamicGI_Lab", "lab.roughness", &lab.glossyRoughness, 0.06f, 0.95f, false,
                 "DynamicGI_Lab glossy indirect surface roughness [0.06..0.95]", "--lab-roughness", "lab_roughness");
}

void RegisterLaunchOptions(OptionRegistry& reg,
                           AppConfig& cfg,
                           LaunchExtras& extras,
                           const LaunchOptionPolicy& policy) {
    // Shared safe camera override (Desktop --cam / Android Intent cam)
    reg.AddAction(
        "App", "app.cam",
        [&extras](const std::string& raw, std::string& err) -> bool {
            return ParseCameraTuple(raw, extras.camera, err);
        },
        "Override camera target,dist,yaw,pitch (tx,ty,tz,d,y,p)", "--cam", "cam");

    // Desktop-only launch & filesystem options (excluded on Android so untrusted Intents cannot override window/mode/paths)
    if (!policy.isAndroid) {
        reg.AddAction(
            "App", "app.width",
            [&cfg, &extras](const std::string& raw, std::string& err) -> bool {
                uint32_t wv = 0;
                if (!OptionRegistry::ParseUInt32(raw, wv)) {
                    err = "expected non-negative integer";
                    return false;
                }
                if (wv == 0) extras.hasZeroDimRequest = true;
                cfg.width = std::max(1u, wv);
                return true;
            },
            "Display width in pixels (default 1280)", "--width");

        reg.AddAction(
            "App", "app.height",
            [&cfg, &extras](const std::string& raw, std::string& err) -> bool {
                uint32_t hv = 0;
                if (!OptionRegistry::ParseUInt32(raw, hv)) {
                    err = "expected non-negative integer";
                    return false;
                }
                if (hv == 0) extras.hasZeroDimRequest = true;
                cfg.height = std::max(1u, hv);
                return true;
            },
            "Display height in pixels (default 720)", "--height");

        reg.AddBool("App", "app.headless", &cfg.headless,
                    "Run offscreen without a window", "--headless", "", true, true);
        reg.AddBool("App", "app.vsync", &cfg.vsync,
                    "Enable VSync (use --no-vsync to disable)", "--no-vsync", "", true, false);
        reg.AddAction(
            "App", "app.frames",
            [&extras](const std::string& raw, std::string& err) -> bool {
                uint32_t fv = 0;
                if (!OptionRegistry::ParseUInt32(raw, fv) || fv == 0) {
                    err = "expected positive integer";
                    return false;
                }
                extras.maxFrames = fv;
                extras.hasExplicitFrames = true;
                return true;
            },
            "Run N frames then exit (default 16 in headless)", "--frames");

        reg.AddBool("App", "app.lab_self_test", &extras.runLabSelfTest,
                    "Run pure-CPU DynamicGI_Lab unit assertions and exit", "--lab-self-test", "", true, true);
        reg.AddBool("App", "app.core_self_test", &extras.runCoreSelfTest,
                    "Run pure-CPU Core infrastructure unit assertions and exit", "--core-self-test", "", true, true);
        reg.AddString("App", "app.model_self_test", &extras.modelSelfTestPath,
                      "Verify a self-describing ModelBundle (manifest.json + SHA-256 + FP64 golden vectors) and exit",
                      "--model-self-test", "", true,
                      [](const std::string& raw, std::string& err) -> bool {
                          if (raw.empty() || raw.rfind("--", 0) == 0) {
                              err = "--model-self-test requires a bundle directory or manifest.json path";
                              return false;
                          }
                          return true;
                      });

        reg.AddString("Scene", "scene.gltf", &cfg.gltfPath, "Load custom glTF 2.0 / .glb scene", "--gltf");
        reg.AddString("Neural", "neural.weights_upscaler", &cfg.upscalerWeightsPath,
                      "Load .mnrw upscaler weights", "--weights-upscaler");
        reg.AddString("Neural", "neural.weights_mlp", &cfg.inlineMlpWeightsPath,
                      "Load .mnrw inline MLP weights", "--weights-mlp");
        reg.AddString("Research", "research.benchmark", &extras.benchmarkDir,
                      "Run deterministic benchmark & save CSV/JSON", "--benchmark");
        reg.AddString("Research", "research.dump_dataset", &extras.dumpDatasetDir,
                      "Dump G-Buffer + Neural dataset on final frame", "--dump-dataset");
        reg.AddString("Research", "research.export_gi_layout", &extras.exportGiLayoutPath,
                      "Export static UV2 Lightmap Atlas layout JSON and exit", "--export-gi-layout");
        reg.AddString("Research", "research.screenshot", &extras.screenshotPath,
                      "Save PNG screenshot on final frame", "--screenshot");
        reg.AddAction(
            "TOD", "tod.jump",
            [&extras](const std::string& spec, std::string& err) -> bool {
                if (spec.empty() || spec.back() == ',') {
                    err = "expected frame:hour[,frame:hour,...]";
                    return false;
                }
                size_t pos = 0;
                while (pos < spec.size()) {
                    size_t comma = spec.find(',', pos);
                    std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
                    size_t colon = tok.find(':');
                    if (tok.empty() || colon == std::string::npos || colon == 0 ||
                        colon + 1 >= tok.size() || tok.find(':', colon + 1) != std::string::npos) {
                        err = "invalid --tod-jump token '" + tok + "' (expected <uint_frame>:<float_hour>)";
                        return false;
                    }
                    uint32_t jf = 0;
                    float jh = 12.0f;
                    if (!OptionRegistry::ParseUInt32(tok.substr(0, colon), jf) ||
                        !OptionRegistry::ParseFloat(tok.substr(colon + 1), jh)) {
                        err = "invalid numeric value in --tod-jump token '" + tok + "'";
                        return false;
                    }
                    extras.todJumps.push_back({jf, jh});
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
                return true;
            },
            "Schedule discrete TOD jumps (frame:hour[,frame:hour])", "--tod-jump");
    }

    // --- DynamicGI_Lab Launch / Script / Snapshot / Transport / Capture ---
    reg.AddAction(
        "DynamicGI_Lab", "lab.case",
        [&cfg, &extras](const std::string& raw, std::string& err) -> bool {
            if (!IsValidLabCaseName(raw)) {
                err = "unknown DynamicGI_Lab case '" + raw + "'";
                return false;
            }
            extras.hasLabScript = true;
            cfg.initialLabControls.caseName = raw;
            return true;
        },
        "DynamicGI_Lab case (door, black, pan, maze, ...)", "--lab-case", "lab_case");

    reg.AddAction(
        "DynamicGI_Lab", "lab.seed",
        [&cfg, &extras](const std::string& raw, std::string& err) -> bool {
            uint32_t v = 0;
            if (!OptionRegistry::ParseUInt32(raw, v)) {
                err = "expected non-negative integer seed";
                return false;
            }
            extras.hasLabScript = true;
            cfg.initialLabControls.worldSeed = v;
            return true;
        },
        "DynamicGI_Lab world seed (0 = room_v1)", "--lab-seed", "lab_seed");

    reg.AddAction(
        "DynamicGI_Lab", "lab.frame",
        [&cfg, &extras](const std::string& raw, std::string& err) -> bool {
            uint32_t v = 0;
            if (!OptionRegistry::ParseUInt32(raw, v)) {
                err = "expected non-negative integer frame";
                return false;
            }
            extras.hasLabScript = true;
            cfg.labFixedSingleFrame = true;
            cfg.initialLabControls.logicalFrame = v;
            cfg.initialLabControls.forceColdHistory = true;
            cfg.initialLabControls.playing = false;
            return true;
        },
        "DynamicGI_Lab fixed cold-start frame (requires --frames 1)", "--lab-frame", "lab_frame");

    reg.AddAction(
        "DynamicGI_Lab", "lab.snapshot",
        [&cfg, policy](const std::string& raw, std::string& err) -> bool {
            if (policy.isAndroid) {
                if (policy.androidExternalDataDir.empty() || !IsSafeAndroidLocalFilename(raw, ".mnrgi")) {
                    err = "Android lab_snapshot requires non-empty externalDataPath and a safe local *.mnrgi filename";
                    return false;
                }
                cfg.labSnapshotPath = FileSystem::JoinPath(policy.androidExternalDataDir, raw);
                return true;
            }
            if (raw.empty() || raw.rfind("--", 0) == 0) {
                err = "--lab-snapshot requires a file path";
                return false;
            }
            cfg.labSnapshotPath = raw;
            return true;
        },
        "Replay frozen MNRGI snapshot file", "--lab-snapshot", "lab_snapshot", false, "", true);

    reg.AddEnum<LabTransportMode>(
        "DynamicGI_Lab", "lab.transport", &cfg.labTransportMode,
        {
            {"off", LabTransportMode::Off},
            {"inputs", LabTransportMode::Inputs},
            {"b3", LabTransportMode::B3},
        },
        "Fixed world-point GPU E4/B3 transport mode (off|inputs|b3)",
        "--lab-transport", "lab_transport", true);

    reg.AddBool("DynamicGI_Lab", "lab.transport_detail", &cfg.labTransportDetail,
                "Emit per-stage GPU timestamps inside LabTransportPass",
                "--lab-transport-detail", "lab_transport_detail", true, true);

    reg.AddAction(
        "DynamicGI_Lab", "lab.perf_csv",
        [&cfg, policy](const std::string& raw, std::string& err) -> bool {
            if (policy.isAndroid) {
                if (policy.androidExternalDataDir.empty() || !IsSafeAndroidLocalFilename(raw, ".csv")) {
                    err = "Android lab_perf_csv requires non-empty externalDataPath and a safe local *.csv filename";
                    return false;
                }
                cfg.labPerfCsvPath = FileSystem::JoinPath(policy.androidExternalDataDir, raw);
                return true;
            }
            if (raw.empty() || raw.rfind("--", 0) == 0) {
                err = "--lab-perf-csv requires a file path";
                return false;
            }
            cfg.labPerfCsvPath = raw;
            return true;
        },
        "Write per-frame raw CPU/GPU timing samples to CSV", "--lab-perf-csv", "lab_perf_csv", false, "", true);

    reg.AddUInt32("DynamicGI_Lab", "lab.perf_frames", &cfg.labPerfMaxFrames, 1u, 200000u,
                  "Auto-flush perf CSV after N frames (1..200000)", "", "lab_perf_frames", true);

    reg.AddAction(
        "DynamicGI_Lab", "lab.gnn_weights",
        [&cfg, policy](const std::string& raw, std::string& err) -> bool {
            if (policy.isAndroid) {
                if (policy.androidExternalDataDir.empty() || !IsSafeAndroidLocalFilename(raw, ".mnrw")) {
                    err = "Android lab_gnn_weights requires non-empty externalDataPath and a safe local *.mnrw filename";
                    return false;
                }
                cfg.labGnnWeightsPath = FileSystem::JoinPath(policy.androidExternalDataDir, raw);
                return true;
            }
            if (raw.empty() || raw.rfind("--", 0) == 0) {
                err = "--lab-gnn-weights requires a .mnrw file path";
                return false;
            }
            cfg.labGnnWeightsPath = raw;
            return true;
        },
        "Override ZeroConservingAnchorGNN_2h .mnrw weight file", "--lab-gnn-weights", "lab_gnn_weights", false, "", true);

    if (!policy.isAndroid) {
        reg.AddString(
            "DynamicGI_Lab", "lab.gnn_dump", &cfg.labGnnDumpPath,
            "Write MNRGNN01 GPU parity dump for LabGiSolverPass after final frame",
            "--lab-gnn-dump", "", true,
            [](const std::string& raw, std::string& err) -> bool {
                if (raw.empty() || raw.rfind("--", 0) == 0) {
                    err = "--lab-gnn-dump requires an output file path";
                    return false;
                }
                return true;
            });
        reg.AddString(
            "DynamicGI_Lab", "lab.dump", &cfg.labDumpDir,
            "Write DynamicGI_Lab run directory (manifest.json + frames/)",
            "--lab-dump", "", true,
            [](const std::string& raw, std::string& err) -> bool {
                if (raw.empty() || raw.rfind("--", 0) == 0) {
                    err = "--lab-dump requires a directory path";
                    return false;
                }
                return true;
            });

        reg.AddAction(
            "DynamicGI_Lab", "lab.capture",
            [&cfg](const std::string& spec, std::string& err) -> bool {
                if (spec.empty() || spec.back() == ',') {
                    err = "expected comma-separated non-negative frame integers";
                    return false;
                }
                size_t pos = 0;
                while (pos < spec.size()) {
                    size_t comma = spec.find(',', pos);
                    std::string tok = (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
                    uint32_t fv = 0;
                    if (!OptionRegistry::ParseUInt32(tok, fv)) {
                        err = "invalid frame token '" + tok + "'";
                        return false;
                    }
                    cfg.labCaptureFrames.push_back(fv);
                    if (comma == std::string::npos) break;
                    pos = comma + 1;
                }
                return true;
            },
            "Comma-separated logical frames for full GPU image readback", "--lab-capture");
    }
}

bool ValidateLaunchConfig(AppConfig& cfg,
                          LaunchExtras& extras,
                          const OptionRegistry& reg,
                          bool isAndroid,
                          std::string& outError) {
    const bool lab = (cfg.initialSettings.scenePreset == ScenePreset::DynamicGiLab);
    const bool anySelfTest = extras.runLabSelfTest || extras.runCoreSelfTest || !extras.modelSelfTestPath.empty();

    // Reject mode incompatibilities FIRST (zero filesystem side effects) before
    // LabCapture::BeginRun invalidates any pre-existing manifest in --lab-dump.
    if (anySelfTest && !cfg.optionOverrides.empty()) {
        outError = "unknown --set option '" + cfg.optionOverrides.front().first + "' cannot be used with self-test.";
        return false;
    }

    if (!cfg.labDumpDir.empty()) {
        if (!lab) {
            outError = "--lab-dump requires --scene gilab and a writable capture directory.";
            return false;
        }
        if (anySelfTest || !extras.exportGiLayoutPath.empty() || !cfg.gltfPath.empty()) {
            outError = "--lab-dump is incompatible with self-test, --gltf or layout export.";
            return false;
        }
        // Invalidate any pre-existing manifest.json (complete=false) before remaining Lab option checks
        // so a failed capture run targeting an existing directory can never leave a stale complete=true manifest.
        if (!LabCapture::BeginRun(cfg.labDumpDir)) {
            outError = "--lab-dump requires --scene gilab and a writable capture directory.";
            return false;
        }
    } else if (!cfg.labCaptureFrames.empty()) {
        outError = "--lab-capture requires --lab-dump.";
        return false;
    }

    if (!cfg.labSnapshotPath.empty()) {
        if (!lab || extras.hasLabScript || anySelfTest ||
            !extras.exportGiLayoutPath.empty() || !cfg.gltfPath.empty()) {
            outError = "lab_snapshot requires scene=gilab without case/seed/frame, self-test, glTF or layout export.";
            return false;
        }
        cfg.labFixedSingleFrame = !cfg.labDumpDir.empty();
    }

    if (cfg.labTransportMode != LabTransportMode::Off || cfg.labTransportDetail ||
        (isAndroid && reg.WasSet("lab.transport"))) {
        if (!lab || cfg.labSnapshotPath.empty()) {
            outError = "lab_transport requires scene=gilab and a valid lab_snapshot.";
            return false;
        }
        if (cfg.labTransportDetail && cfg.labTransportMode == LabTransportMode::Off) {
            outError = "lab_transport_detail requires lab_transport inputs|b3.";
            return false;
        }
        if (cfg.labTransportMode != LabTransportMode::Off && cfg.initialLabControls.solver != LabSolverMode::None) {
            outError = "lab_transport cannot be combined with lab_solver b3|n3_gnn.";
            return false;
        }
    }

    if (!cfg.labPerfCsvPath.empty() && (!lab || !cfg.labDumpDir.empty())) {
        outError = "lab_perf_csv requires scene=gilab and cannot be combined with --lab-dump.";
        return false;
    }

    if (reg.WasSet("lab.perf_frames") && cfg.labPerfCsvPath.empty()) {
        outError = "lab_perf_frames requires lab_perf_csv.";
        return false;
    }

    if (!cfg.labGnnDumpPath.empty() && (!lab || cfg.initialLabControls.solver == LabSolverMode::None)) {
        outError = "--lab-gnn-dump requires --scene gilab and --lab-solver b3|n3_gnn.";
        return false;
    }

    if (!isAndroid && !anySelfTest) {
        if (extras.hasZeroDimRequest && (lab || !cfg.labDumpDir.empty())) {
            outError = "DynamicGI_Lab requires strictly positive --width and --height (>= 1).";
            return false;
        }
        if (cfg.labFixedSingleFrame) {
            if (extras.hasExplicitFrames && extras.maxFrames != 1) {
                outError = "A fixed Lab capture requires --frames 1 (got --frames " + std::to_string(extras.maxFrames) + ").";
                return false;
            }
            extras.maxFrames = 1;
        }
        if (cfg.headless && extras.maxFrames == 0) {
            extras.maxFrames = extras.benchmarkDir.empty() ? 16u : 120u;
        }
    }

    return true;
}

bool RunCoreInfraSelfTest(std::string* outReport) {
    std::ostringstream log;
    bool allOk = true;
    auto check = [&](bool cond, const char* name) {
        log << (cond ? "[PASS] " : "[FAIL] ") << name << "\n";
        if (!cond) allOk = false;
    };

    // 1. Strict scalar parsers
    bool b = false;
    int iv = 0;
    uint32_t uv = 0;
    float fv = 0.0f;
    check(OptionRegistry::ParseBool("true", b) && b, "ParseBool true");
    check(OptionRegistry::ParseBool("0", b) && !b, "ParseBool 0");
    check(!OptionRegistry::ParseBool("maybe", b), "ParseBool rejects garbage");
    check(OptionRegistry::ParseInt("-42", iv) && iv == -42, "ParseInt negative");
    check(!OptionRegistry::ParseInt("12abc", iv), "ParseInt rejects trailing garbage");
    check(!OptionRegistry::ParseInt("+5", iv), "ParseInt rejects leading +");
    check(OptionRegistry::ParseUInt32("12345", uv) && uv == 12345u, "ParseUInt32 valid");
    check(!OptionRegistry::ParseUInt32("-1", uv), "ParseUInt32 rejects negative");
    check(OptionRegistry::ParseFloat("0.5", fv) && std::abs(fv - 0.5f) < 1e-6f, "ParseFloat valid");
    check(!OptionRegistry::ParseFloat("0x1p0", fv), "ParseFloat rejects hex float");
    check(!OptionRegistry::ParseFloat("nan", fv), "ParseFloat rejects NaN");
    check(!OptionRegistry::ParseFloat("inf", fv), "ParseFloat rejects Inf");
    check(!OptionRegistry::ParseFloat("+1.0", fv), "ParseFloat rejects leading +");

    // 2. Registration, CLI aliases, --set, deferred overrides, duplicate rejection, generation tracking
    OptionRegistry reg;
    bool shadows = true;
    int mip = 0;
    float scale = 0.5f;
    std::string path;
    check(reg.AddBool("Render", "render.shadows", &shadows, "Shadows", "", "shadows"), "AddBool render.shadows");
    check(reg.AddCliAlias("render.shadows", "--no-shadows", true, "false"), "AddCliAlias --no-shadows");
    check(reg.AddInt("NTC", "ntc.mip", &mip, 0, 2, true, "Mip", "--ntc-mip", "ntc_mip"), "AddInt ntc.mip");
    check(reg.AddFloat("Render", "render.scale", &scale, 0.25f, 1.0f, true, "Scale", "--scale", "scale"), "AddFloat render.scale");
    check(reg.AddString("Lab", "lab.snapshot", &path, "Snap", "--lab-snapshot", "lab_snapshot", true), "AddString dup-checked");
    check(!reg.AddString("Lab", "lab.snapshot", &path, "Dup"), "Reject duplicate key registration");

    std::vector<std::pair<std::string, std::string>> deferred;
    bool helpReq = false;
    std::string err;
    const char* argv1[] = {
        "exe", "--no-shadows", "--ntc-mip", "9", "--set", "render.scale=0.75",
        "--lab-snapshot", "a.mnrgi", "--set", "future.mod.alpha=3.5"
    };
    check(reg.ParseCliArgv(10, argv1, deferred, helpReq, err, true), "ParseCliArgv valid + deferred");
    check(!helpReq && !shadows && mip == 2 && std::abs(scale - 0.75f) < 1e-6f && path == "a.mnrgi",
          "ParseCliArgv values + clamp");
    check(deferred.size() == 1 && deferred[0].first == "future.mod.alpha" && deferred[0].second == "3.5",
          "ParseCliArgv captured deferred --set");
    check(reg.GetGeneration() == 4 && reg.GetGroupGeneration("Render") == 2, "Option generation tracking");

    const char* argvDup[] = {"exe", "--lab-snapshot", "b.mnrgi"};
    check(!reg.ParseCliArgv(3, argvDup, deferred, helpReq, err, true), "Duplicate reject fails closed");

    const char* argvBad[] = {"exe", "--not-a-real-flag"};
    check(!reg.ParseCliArgv(2, argvBad, deferred, helpReq, err, true), "Unknown CLI flag fails closed");

    const char* argvBadSet[] = {"exe", "--set", "missing_equals"};
    check(!reg.ParseCliArgv(3, argvBadSet, deferred, helpReq, err, true), "Malformed --set fails closed");

    // 3. Android Intent policy: sandbox isolation, deterministic registration-order precedence, and malformed "set."
    {
        auto testAndroid = [&](const std::vector<std::pair<std::string, std::string>>& extras,
                               bool allowDeferred, AppConfig& outCfg) -> bool {
            LaunchExtras lx{};
            OptionRegistry r;
            RegisterRuntimeOptions(r, outCfg.initialSettings, outCfg.initialLabControls);
            RegisterLaunchOptions(r, outCfg, lx, {true, "/data/ext"});
            std::vector<std::pair<std::string, std::string>> def;
            std::string e;
            return r.ApplyIntentExtras(extras, def, e, allowDeferred);
        };

        // Desktop-only & path-traversal keys must fail closed on Android
        AppConfig c{};
        check(!testAndroid({{"set.app.headless", "true"}}, false, c), "Android rejects set.app.headless");
        check(!testAndroid({{"set.app.width", "16384"}}, false, c), "Android rejects set.app.width");
        check(!testAndroid({{"set.scene.gltf", "/etc/passwd"}}, false, c), "Android rejects set.scene.gltf");
        check(!testAndroid({{"set.lab.snapshot", "../../x.mnrgi"}}, false, c), "Android rejects set.lab.snapshot traversal");
        check(!testAndroid({{"set.lab.perf_csv", "/tmp/x.csv"}}, false, c), "Android rejects set.lab.perf_csv absolute path");
        check(!testAndroid({{"set.", "1"}}, true, c), "Android rejects empty 'set.' key");

        // Safe local filenames accepted
        AppConfig cValid{};
        check(testAndroid({{"set.lab.snapshot", "valid.mnrgi"}, {"set.lab.perf_csv", "out.csv"}}, false, cValid) &&
              cValid.labSnapshotPath == "/data/ext/valid.mnrgi" &&
              cValid.labPerfCsvPath == "/data/ext/out.csv",
              "Android accepts safe local set.lab.snapshot & set.lab.perf_csv");

        // Fail-closed: lab_transport cannot be combined with lab_solver b3|n3_gnn
        {
            AppConfig cClash{};
            LaunchExtras lxClash{};
            OptionRegistry rClash;
            RegisterRuntimeOptions(rClash, cClash.initialSettings, cClash.initialLabControls);
            RegisterLaunchOptions(rClash, cClash, lxClash, {false, ""});
            const char* clashArgv[] = {
                "mnr", "--scene", "gilab", "--lab-snapshot", "x.mnrgi",
                "--lab-transport", "b3", "--lab-solver", "n3_gnn"
            };
            std::vector<std::pair<std::string, std::string>> defClash;
            bool helpClash = false;
            std::string eClash;
            const bool parsed = rClash.ParseCliArgv(9, clashArgv, defClash, helpClash, eClash, false);
            const bool validated = parsed && ValidateLaunchConfig(cClash, lxClash, rClash, false, eClash);
            check(!validated, "ValidateLaunchConfig rejects combining --lab-transport with --lab-solver");
        }

        // Registration-order precedence for set.* (quality runs before gtao.half_res; tex.split runs before debug.view)
        AppConfig cPrec{};
        check(testAndroid({
                  {"android.intent.extra.PROFILE", "ignored_os"},
                  {"set.gtao.half_res", "false"},
                  {"set.render.quality", "low"},
                  {"set.debug.view", "final"},
                  {"set.tex.split", "true"}
              }, false, cPrec),
              "Android registration-order set.* applies cleanly");
        check(!cPrec.initialSettings.gtaoHalfRes, "Android set.render.quality=low does not clobber set.gtao.half_res=false");
        check(cPrec.initialSettings.debugView == DebugViewMode::FinalComposite,
              "Android set.tex.split=true does not clobber set.debug.view=final");
    }

    // 4. TelemetrySink accounting
    TelemetrySink sink;
    sink.RecordTag("Lab", "mode", "b3");
    sink.RecordMetric("Lab", "ms", 0.825, "ms");
    sink.RecordMemory("LabTransport", "resident", 1518192ull);
    sink.RecordMemory("RenderTargets", "transient", 4096ull);
    check(sink.GetTotalMemoryBytes() == 1522288ull && sink.GetOwnerMemoryBytes("LabTransport") == 1518192ull,
          "TelemetrySink memory accounting");
    check(sink.FormatSummary("Lab") == "mode=b3 ms=0.825ms", "TelemetrySink group summary");

    // 5. FramePerfRecorder fail-closed on invalid path
    FramePerfRecorder rec;
    rec.Reset({"/nonexistent_dir_r1_test_99999/sub/perf.csv", 1, "b3", false});
    class DummyProfiler final : public rhi::IRhiProfiler {
    public:
        const std::vector<rhi::ScopeTiming>& GetLastTimings() const override { return mT; }
        float GetTotalGpuMs() const override { return 1.0f; }
        float GetLastFrameGpuMs() const override { return 1.0f; }
        float GetLastFrameGpuSpanMs() const override { return 1.0f; }
        uint64_t GetLastResolvedFrameNumber() const override { return 0; }
        bool HasResolvedFrame() const override { return true; }
    private:
        std::vector<rhi::ScopeTiming> mT;
    } dp;
    rec.RecordFrame(0, 8.3f, dp, {640, 360}, {1280, 720}, 1024);
    check(rec.IsFlushed() && rec.HasWriteError() && !rec.Flush(), "FramePerfRecorder unwritable path fails closed");

    // 6. R2 RenderGraph RenderStage deterministic sorting
    {
        class TagPass final : public IRenderPass {
        public:
            explicit TagPass(const char* n) : mName(n) {}
            const char* GetName() const override { return mName; }
            bool Initialize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) override { return true; }
            void OnResize(rhi::IRhiDevice&, const RenderTargets&, rhi::Format) override {}
            void Execute(FrameContext&) override {}
            void Destroy(rhi::IRhiDevice&) override {}
        private:
            const char* mName;
        };
        RenderGraph g;
        g.AddPass<TagPass>(RenderStage::Composite, 0, "comp");
        g.AddPass<TagPass>(RenderStage::Geometry, 10, "geo_late");
        g.AddPass<TagPass>(RenderStage::Shadow, 0, "shadow");
        g.AddPass<TagPass>(RenderStage::Geometry, 0, "geo_early");
        g.AddPass<TagPass>(RenderStage::Geometry, 0, "geo_early_2");
        const auto& ord = g.GetOrderedPasses();
        check(ord.size() == 5 &&
              std::string(ord[0]->GetName()) == "shadow" &&
              std::string(ord[1]->GetName()) == "geo_early" &&
              std::string(ord[2]->GetName()) == "geo_early_2" &&
              std::string(ord[3]->GetName()) == "geo_late" &&
              std::string(ord[4]->GetName()) == "comp",
              "RenderGraph sorts deterministically by (RenderStage, priority, insertionOrder)");
    }

    // 7. R2 DebugViewRegistry publish / select / stale-handle protection
    {
        DebugViewRegistry dv;
        rhi::TextureHandle h1{101};
        rhi::TextureHandle h2{202};
        dv.Publish("Test / A", h1, DebugVizMode::GrayscaleLinear, 2.5f);
        dv.Publish("Test / A", h2, DebugVizMode::HeatmapScaled, 3.0f);
        dv.Select("Test / A");
        const auto* sel = dv.GetActiveSelection();
        check(sel != nullptr && sel->texture == h2 && sel->viz == DebugVizMode::HeatmapScaled &&
              std::abs(sel->scale - 3.0f) < 1e-6f,
              "DebugViewRegistry publish overwrite & active selection");
        dv.BeginFrame(); // clears stale per-frame handles while retaining known view names
        check(dv.GetActiveSelection() == nullptr && dv.GetKnownViewNames().size() == 1 &&
              dv.GetKnownViewNames()[0] == "Test / A",
              "DebugViewRegistry BeginFrame clears stale handles & preserves view names");
    }

    // 8. R2 ModuleRegistry option + telemetry lifecycle
    {
        class DummyMod final : public IResearchModule {
        public:
            const char* GetId() const override { return "dummy_r2"; }
            const char* GetDisplayName() const override { return "Dummy R2"; }
            void RegisterOptions(OptionRegistry& o) override {
                o.AddFloat("Dummy", "dummy_r2.alpha", &alpha, 0.0f, 10.0f, true, "Alpha");
            }
            void ReportTelemetry(TelemetrySink& s) const override {
                s.RecordMetric("Dummy", "alpha", alpha);
                s.RecordMemory("Dummy", "resident", 4096);
            }
            float alpha = 1.0f;
        };
        ModuleRegistry mr;
        auto* dm = mr.Add<DummyMod>();
        OptionRegistry or2;
        mr.RegisterAllOptions(or2);
        std::string e2;
        check(or2.Set("dummy_r2.alpha", "4.25", e2) && std::abs(dm->alpha - 4.25f) < 1e-6f,
              "ModuleRegistry option routing");
        TelemetrySink ts2;
        mr.ReportAllTelemetry(ts2);
        check(ts2.GetOwnerMemoryBytes("Dummy") == 4096 && mr.FindById("dummy_r2") == dm,
              "ModuleRegistry telemetry & lookup");
    }

    // 9. R2 SceneFactoryRegistry register & duplicate rejection
    {
        auto& sf = SceneFactoryRegistry::Instance();
        const std::string key = "__r2_selftest_scene";
        const bool firstReg = sf.Has(key) ? true : sf.Register(key, [](Scene&, rhi::IRhiDevice&) { return true; });
        check(firstReg && sf.Has(key) && !sf.Register(key, [](Scene&, rhi::IRhiDevice&) { return true; }),
              "SceneFactoryRegistry register & duplicate rejection");
    }

    // 10. R3 ResourceBlackboard publish, SeedFromRenderTargets & BeginFrame stale-handle clear
    {
        ResourceBlackboard bb;
        RenderTargets rt{};
        rt.sceneColor = rhi::TextureHandle{11};
        rt.depth = rhi::TextureHandle{22};
        rt.dummyBlack = rhi::TextureHandle{33};
        bb.BeginFrame();
        bb.SeedFromRenderTargets(rt, rhi::TextureHandle{44});
        bb.PublishTexture("Custom.Out", rhi::TextureHandle{55});
        bb.MarkPersistentReset("Gtao.History");
        check(bb.SceneColor() == rhi::TextureHandle{11} &&
              bb.Depth() == rhi::TextureHandle{22} &&
              bb.DummyBlack() == rhi::TextureHandle{33} &&
              bb.GetTexture("Backbuffer") == rhi::TextureHandle{44} &&
              bb.GetTexture("Custom.Out") == rhi::TextureHandle{55} &&
              bb.WasPersistentReset("Gtao.History") &&
              !bb.WasPersistentReset("Neural.History0"),
              "ResourceBlackboard seeding, publish & persistent reset flags");
        bb.BeginFrame();
        check(!bb.HasTexture("Custom.Out") && !bb.WasPersistentReset("Gtao.History") && bb.TextureCount() == 0,
              "ResourceBlackboard BeginFrame clears stale handles");
    }

    // 11. R3 TransientTexturePool byte estimation & interval aliasing planner
    {
        const rhi::TextureDesc dRgba16f{640, 360, 1, 1, rhi::TextureType::Tex2D,
                                        rhi::Format::R16G16B16A16_Float,
                                        rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled, "t0"};
        const rhi::TextureDesc dR8{640, 360, 1, 1, rhi::TextureType::Tex2D,
                                   rhi::Format::R8_Unorm,
                                   rhi::TextureUsage::Storage | rhi::TextureUsage::Sampled, "t1"};
        const rhi::TextureDesc dInvalid{0, 360, 1, 1, rhi::TextureType::Tex2D,
                                        rhi::Format::R16G16B16A16_Float,
                                        rhi::TextureUsage::Storage, "bad"};
        check(TransientTexturePool::EstimateTextureBytes(dRgba16f) == 640ull * 360ull * 8ull &&
              TransientTexturePool::EstimateTextureBytes(dR8) == 640ull * 360ull * 1ull &&
              TransientTexturePool::EstimateTextureBytes(dInvalid) == 0ull,
              "TransientTexturePool EstimateTextureBytes accuracy & invalid guard");

        const TexturePoolKey kA = TexturePoolKey::FromDesc(dRgba16f);
        const TexturePoolKey kB = TexturePoolKey::FromDesc(dR8);
        std::vector<TransientIntervalRequest> reqs = {
            {kA, 0, 2}, // slot 0
            {kA, 3, 5}, // non-overlapping -> aliases slot 0!
            {kA, 2, 4}, // overlaps [0,2] and [3,5] -> slot 1
            {kB, 0, 1}, // different format -> MUST NOT alias slot 0/1 -> slot 2
            {kB, 2, 3}, // non-overlapping with kB [0,1] -> aliases slot 2!
        };
        std::vector<uint32_t> slots;
        const uint32_t physCount = TransientTexturePool::PlanTransientIntervals(reqs, slots);
        check(physCount == 3u && slots.size() == 5u &&
              slots[0] == slots[1] && slots[2] != slots[0] &&
              slots[3] != slots[0] && slots[3] != slots[2] && slots[4] == slots[3],
              "TransientTexturePool PlanTransientIntervals aliasing & key isolation");
    }

    // 12. R3 RenderGraph AddLambdaPass deterministic stage ordering
    {
        RenderGraph g;
        g.AddLambdaPass(RenderStage::PostProcess, 5, "lambda_post", nullptr, nullptr, nullptr);
        g.AddLambdaPass(RenderStage::AmbientOcclusion, 0, "lambda_ao", nullptr, nullptr, nullptr);
        const auto& ord = g.GetOrderedPasses();
        check(ord.size() == 2 &&
              std::string(ord[0]->GetName()) == "lambda_ao" &&
              std::string(ord[1]->GetName()) == "lambda_post",
              "RenderGraph AddLambdaPass stage ordering");
    }

    // 13. R4 Build-time ShaderReflection table lookup & layout derivation
    {
        const size_t total = rhi::GetReflectedShaderCount();
        const auto* edgeRefl = rhi::FindShaderReflection("template_edge_probe.comp");
        const auto* gtaoRefl = rhi::FindShaderReflection("gtao_denoise.comp");
        const auto* missingRefl = rhi::FindShaderReflection("does_not_exist.comp");
        rhi::BindGroupLayoutDesc edgeBgl{};
        const bool builtEdge = rhi::BuildBindGroupLayoutDescFromShader("template_edge_probe.comp", 0u, edgeBgl);
        rhi::BindGroupLayoutDesc gtaoBgl{};
        const bool builtGtao = rhi::BuildBindGroupLayoutDescFromShader("gtao_denoise.comp", 0u, gtaoBgl, "GtaoTest", {0u});
        check(total >= 50u && edgeRefl != nullptr && gtaoRefl != nullptr && missingRefl == nullptr &&
              edgeRefl->workgroupX == 8u && edgeRefl->workgroupY == 8u && edgeRefl->workgroupZ == 1u &&
              edgeRefl->pushConstantBytes == 16u &&
              builtEdge && edgeBgl.entries.size() == 2u &&
              edgeBgl.entries[0].binding == 0u && edgeBgl.entries[0].type == rhi::BindingType::SampledTexture &&
              edgeBgl.entries[1].binding == 1u && edgeBgl.entries[1].type == rhi::BindingType::StorageTexture &&
              builtGtao && gtaoBgl.entries.size() == 10u &&
              gtaoBgl.entries[0].type == rhi::BindingType::UniformBufferDynamic,
              "ShaderReflection table lookup, workgroups & BindGroupLayout derivation");
    }

    // 14. R4 FrameUniformArena alignment math & overflow protection
    {
        check(FrameUniformArena::AlignUp(0u, 256u) == 0u &&
              FrameUniformArena::AlignUp(1u, 256u) == 256u &&
              FrameUniformArena::AlignUp(256u, 256u) == 256u &&
              FrameUniformArena::AlignUp(257u, 256u) == 512u &&
              FrameUniformArena::AlignUp(UINT64_MAX - 10u, 256u) == UINT64_MAX,
              "FrameUniformArena AlignUp boundary & overflow guard");
    }

    // 15. R4 BindGroupCacheKey canonical ordering & exact structural equality
    {
        using E = rhi::BindGroupEntry;
        const rhi::BindGroupLayoutHandle lay{7};
        const auto k1 = BindGroupCacheKey::Build(lay, {
            E::StorageTex(1, rhi::TextureHandle{20}),
            E::Texture(0, rhi::TextureHandle{10}),
        });
        const auto k2 = BindGroupCacheKey::Build(lay, {
            E::Texture(0, rhi::TextureHandle{10}),
            E::StorageTex(1, rhi::TextureHandle{20}),
        });
        const auto k3 = BindGroupCacheKey::Build(lay, {
            E::Texture(0, rhi::TextureHandle{10}),
            E::StorageTex(1, rhi::TextureHandle{21}),
        });
        auto tGeneral = E::Texture(0, rhi::TextureHandle{10});
        tGeneral.textureState = rhi::ResourceState::StorageReadWrite;
        const auto k4 = BindGroupCacheKey::Build(lay, {
            tGeneral,
            E::StorageTex(1, rhi::TextureHandle{20}),
        });
        check(k1 == k2 && !(k1 == k3) && !(k1 == k4) &&
              k1.entries[0].binding == 0u && k1.entries[1].binding == 1u,
              "BindGroupCacheKey order-independence, textureState & exact handle inequality");
    }

    // 16. R5 NeuralTensorDesc arbitrary rank 1..4, INT4 packing & overflow guard
    {
        const auto t1 = NeuralTensorDesc::Make1D("v", 17, NeuralDType::Int4);
        const auto t2 = NeuralTensorDesc::Make2D("pts", 128, 32, NeuralDType::Float16);
        const auto t3 = NeuralTensorDesc::Make3D("vol", 4, 8, 16, NeuralDType::Int8);
        const auto t4 = NeuralTensorDesc::Make4D("img", 1, 32, 8, 8, NeuralDType::Float32);
        NeuralTensorDesc tBad = NeuralTensorDesc::Make2D("bad", 0, 16, NeuralDType::Float32);
        NeuralTensorDesc tOvf = NeuralTensorDesc::Make2D("ovf", 10000000000LL, 10000000000LL, NeuralDType::Float32);
        bool int4MaxOk = true;
        if constexpr (sizeof(size_t) == 8u) {
            const auto tMax4 = NeuralTensorDesc::Make2D("max4", 4294967297LL, 4294967295LL, NeuralDType::Int4);
            const auto tMaxFp32 = NeuralTensorDesc::Make2D("maxf", 4294967297LL, 4294967295LL, NeuralDType::Float32);
            int4MaxOk = tMax4.HasValidShape() && tMax4.ElementCount() == SIZE_MAX &&
                        tMax4.ByteSize() == (SIZE_MAX / 2u) + 1u &&
                        tMaxFp32.HasValidShape() && tMaxFp32.ByteSize() == 0u;
        }
        check(t1.HasValidShape() && t1.ElementCount() == 17u && t1.ByteSize() == 9u &&
              t2.HasValidShape() && t2.EffectiveRank() == 2u && t2.ByteSize() == 128u * 32u * 2u &&
              t3.HasValidShape() && t3.EffectiveRank() == 3u && t3.ByteSize() == 512u &&
              t4.HasValidShape() && t4.EffectiveRank() == 4u && t4.ByteSize() == 32u * 64u * 4u &&
              !tBad.HasValidShape() && !tOvf.HasValidShape() && int4MaxOk,
              "NeuralTensorDesc arbitrary rank 1..4, INT4 SIZE_MAX packing & overflow guard");
    }

    // 17. R5 FIPS 180-4 SHA-256 NIST reference test vectors
    {
        const std::string hEmpty = ComputeSha256Hex(nullptr, 0u);
        const char* sAbc = "abc";
        const std::string hAbc = ComputeSha256Hex(reinterpret_cast<const uint8_t*>(sAbc), 3u);
        const char* s448 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        const std::string h448 = ComputeSha256Hex(reinterpret_cast<const uint8_t*>(s448), 56u);
        check(hEmpty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" &&
              hAbc   == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" &&
              h448   == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
              "SHA-256 matches FIPS 180-4 NIST test vectors");
    }

    // 18. R5 ModelBundle manifest parsing, multi-tensor, overflow & path-traversal rejection
    {
        const std::string validJson = R"({
            "schema_version": 1,
            "id": "dyn_gi_n3_proto",
            "artifacts": {
                "onnx": "model.onnx",
                "onnx_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            },
            "inputs": [
                {"name": "radiance_in", "shape": [64, 16], "dtype": "fp16", "layout": "nchw"},
                {"name": "dir_feat", "shape": [64, 8], "dtype": "fp32"}
            ],
            "outputs": [
                {"name": "radiance_out", "shape": [64, 3], "dtype": "fp32"}
            ],
            "golden": {
                "inputs_f64": ["g_in0.bin", "g_in1.bin"],
                "outputs_f64": ["g_out0.bin"],
                "max_abs_err": 0.005,
                "min_psnr_db": 45.0
            }
        })";
        ModelBundle b{};
        std::string bErr;
        const bool okValid = ParseModelBundleManifestJson(validJson, "bundles/n3", b, bErr);
        check(okValid && b.id == "dyn_gi_n3_proto" && b.inputs.size() == 2u && b.outputs.size() == 1u &&
              b.inputs[0].EffectiveRank() == 2u && b.inputs[0].dtype == NeuralDType::Float16 &&
              b.golden.present && b.golden.inputPaths.size() == 2u && b.golden.outputPaths.size() == 1u,
              "ModelBundle multi-tensor rank-2 manifest parsing");

        const std::string badTravJson = R"({
            "schema_version": 1, "id": "evil",
            "artifacts": {"onnx": "../escape.onnx"},
            "inputs": [{"name": "x", "shape": [1, 4]}],
            "outputs": [{"name": "y", "shape": [1, 4]}]
        })";
        const std::string badOvfJson = R"({
            "schema_version": 1, "id": "ovf",
            "artifacts": {"onnx": "model.onnx"},
            "inputs": [{"name": "x", "shape": [1073741824, 1073741824, 4], "dtype": "fp32"}],
            "outputs": [{"name": "y", "shape": [1, 4]}]
        })";
        ModelBundle bBad{};
        std::string bBadErr;
        check(!ParseModelBundleManifestJson(badTravJson, "bundles/evil", bBad, bBadErr) &&
              !ParseModelBundleManifestJson(badOvfJson, "bundles/ovf", bBad, bBadErr) &&
              !IsSafeBundleRelativePath("/etc/passwd") &&
              !IsSafeBundleRelativePath("C:/windows/win.ini") &&
              !IsSafeBundleRelativePath("sub/../up.onnx") &&
              !IsSafeBundleRelativePath("a//b.onnx") &&
              !IsSafeBundleRelativePath("dir/") &&
              !IsSafeBundleRelativePath("sub\\model.onnx") &&
              IsSafeBundleRelativePath("weights/model.onnx"),
              "ModelBundle rejects path traversal, empty/backslash paths & overflowing tensor byte sizes");
    }

    // 19. R5 NeuralExecutor fail-closed stats & INeuralRuntime default adapter validation
    {
        NeuralExecutor exec;
        std::string err;
        std::vector<NamedTensorView> ins, outs;
        TelemetrySink ts;
        exec.ReportTelemetry(ts);

        NeuralRuntimeManager mgr;
        mgr.Initialize();
        NeuralModelPackage emptyPkg{};
        emptyPkg.featureId = "test_empty";
        std::string fbReason;
        const bool loadedAuto = exec.LoadPackage(mgr, emptyPkg, NeuralBackendKind::Auto, fbReason);
        const auto stAuto = exec.GetStats();
        const bool loadedExplicit = exec.LoadPackage(mgr, emptyPkg, NeuralBackendKind::OnnxRuntimeDirectML, fbReason);
        const auto stExplicit = exec.GetStats();
        mgr.Shutdown();

        class DummyLegacyRt final : public INeuralRuntime {
        public:
            NeuralBackendKind GetKind() const override { return NeuralBackendKind::OnnxRuntimeCpu; }
            const char* GetName() const override { return "DummyLegacy"; }
            bool IsAvailable() const override { return true; }
            bool LoadModel(const NeuralModelPackage&, std::string&) override { return true; }
            bool IsModelLoaded() const override { return true; }
            float InferSync(const float*, const NeuralTensorDesc&, float*, const NeuralTensorDesc&, std::string&) override {
                return 0.5f;
            }
            void Unload() override {}
        } dummyRt;
        float buf[16]{};
        NamedTensorView badRank{"x", buf, nullptr, sizeof(buf), 0u, NeuralTensorDesc::Make2D("x", 4, 4)};
        NamedTensorView zeroRank{"x", buf, nullptr, sizeof(buf), 0u, {"x", {1, 1, 1, 1}, NeuralDType::Float32, NeuralTensorLayout::NCHW, 0u}};
        NamedTensorView tinyBuf{"x", buf, nullptr, 4u, 0u, NeuralTensorDesc::Make4D("x", 1, 4, 2, 2)};
        NamedTensorView ok4d{"x", buf, nullptr, sizeof(buf), 0u, NeuralTensorDesc::Make4D("x", 1, 4, 2, 2)};
        std::vector<NamedTensorView> out1{ok4d};
        std::string adErr;
        const bool rejRank2 = dummyRt.InferNamedSync({badRank}, out1, adErr) < 0.0f;
        const bool rejRank0 = dummyRt.InferNamedSync({zeroRank}, out1, adErr) < 0.0f;
        const bool rejTiny = dummyRt.InferNamedSync({tinyBuf}, out1, adErr) < 0.0f;
        const bool okCall = dummyRt.InferNamedSync({ok4d}, out1, adErr) >= 0.0f;

        check(!loadedAuto && !stAuto.fellBackFromRequest && stAuto.fallbackCount == 0u &&
              !loadedExplicit && stExplicit.fellBackFromRequest && stExplicit.fallbackCount == 1u &&
              !stExplicit.fallbackReason.empty() &&
              !exec.HasExternalRuntime() && exec.GetResidentTensorBytes() == 0ull &&
              exec.RunNamedSync(ins, outs, err) < 0.0f && !err.empty() &&
              rejRank2 && rejRank0 && rejTiny && okCall,
              "NeuralExecutor fallback stats contract & INeuralRuntime default adapter validation");
    }

    if (outReport) *outReport = log.str();
    return allOk;
}

} // namespace mnr
