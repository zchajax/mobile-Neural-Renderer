#include "research/LabCapture.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <vector>

namespace mnr {

namespace {

float HalfToFloat(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t fBits = 0;
    if (exp == 0) {
        if (mant == 0) {
            fBits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            fBits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        fBits = sign | 0x7F800000u | (mant << 13);
    } else {
        fBits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &fBits, sizeof(float));
    return out;
}

bool WritePfmAtomic(const std::string& path, uint32_t w, uint32_t h, int channels, const float* data) {
    if (w == 0 || h == 0 || (channels != 1 && channels != 3) || !data) return false;
    const uint64_t pixelCount = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    const uint64_t payloadBytes = pixelCount * static_cast<uint64_t>(channels) * sizeof(float);
    if (payloadBytes > (512ULL * 1024ULL * 1024ULL)) return false;

    std::ostringstream hdr;
    hdr << (channels == 3 ? "PF\n" : "Pf\n") << w << " " << h << "\n-1.0\n";
    const std::string hdrStr = hdr.str();

    std::vector<uint8_t> out(hdrStr.size() + static_cast<size_t>(payloadBytes));
    std::memcpy(out.data(), hdrStr.data(), hdrStr.size());

    // PFM stores rows bottom-to-top
    float* dst = reinterpret_cast<float*>(out.data() + hdrStr.size());
    const size_t rowFloats = static_cast<size_t>(w) * static_cast<size_t>(channels);
    for (uint32_t y = 0; y < h; ++y) {
        const float* srcRow = data + static_cast<size_t>(h - 1 - y) * rowFloats;
        std::memcpy(dst + static_cast<size_t>(y) * rowFloats, srcRow, rowFloats * sizeof(float));
    }
    return FileSystem::WriteBinaryAtomic(path, out.data(), out.size());
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20u) out += ' ';
        else out.push_back(static_cast<char>(c));
    }
    return out;
}

std::string FormatHex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "0x%016llx", static_cast<unsigned long long>(v));
    return buf;
}

void WriteVec3(std::ostringstream& os, const glm::dvec3& v) {
    os << "[" << v.x << ", " << v.y << ", " << v.z << "]";
}

void WriteMat4RowMajor(std::ostringstream& os, const glm::mat4& m) {
    // GLM stores m[col][row]; emit row-major arrays so Python M @ p matches directly!
    os << "[";
    for (int r = 0; r < 4; ++r) {
        if (r > 0) os << ", ";
        os << "[" << static_cast<double>(m[0][r]) << ", "
           << static_cast<double>(m[1][r]) << ", "
           << static_cast<double>(m[2][r]) << ", "
           << static_cast<double>(m[3][r]) << "]";
    }
    os << "]";
}

bool AllFinite(const std::vector<float>& vals) {
    for (float v : vals) {
        if (!std::isfinite(v)) return false;
    }
    return true;
}

} // namespace

bool LabCapture::CaptureFrame(rhi::IRhiDevice& device,
                              RenderTargets& targets,
                              LabDirectPass& labPass,
                              const LabFrozenFrameMeta& meta,
                              const std::string& runDir,
                              bool captureImages,
                              LabCapturedFrameEntry* outEntry) {
    const uint32_t rw = meta.renderExtent.width;
    const uint32_t rh = meta.renderExtent.height;
    if (rw == 0 || rh == 0) {
        MNR_LOG_ERROR("LabCapture: invalid renderExtent (%ux%u)", rw, rh);
        return false;
    }

    char relBuf[64];
    std::snprintf(relBuf, sizeof(relBuf), "frames/%06u", meta.state.logicalFrame);
    const std::string relDir = relBuf;
    const std::string frameDir = FileSystem::JoinPath(runDir, relDir);
    if (!FileSystem::EnsureDirectory(frameDir)) {
        MNR_LOG_ERROR("LabCapture: failed to create directory %s", frameDir.c_str());
        return false;
    }

    const uint64_t viewKey = ComputeLabViewKey(meta.state.camera, rw, rh);
    const char* rhiName = rhi::BackendTypeName(device.GetBackend());

    // 1. Write state.json (complete authoritative evaluated frame snapshot with lossless IEEE-754 double precision)
    {
        const bool jitterActive = (meta.jitterPixels.x != 0.0f || meta.jitterPixels.y != 0.0f);
        std::ostringstream os;
        os << std::setprecision(17);
        os << "{\n";
        os << "  \"schemaVersion\": " << kSchemaVersion << ",\n";
        os << "  \"layoutVersion\": \"" << EscapeJson(meta.state.layoutVersion) << "\",\n";
        os << "  \"scene\": \"DynamicGI_Lab\",\n";
        os << "  \"rhiBackend\": \"" << rhiName << "\",\n";
        os << "  \"case\": \"" << EscapeJson(meta.state.caseName) << "\",\n";
        os << "  \"worldSeed\": " << meta.state.worldSeed << ",\n";
        os << "  \"logicalFrame\": " << meta.state.logicalFrame << ",\n";
        os << "  \"previousLogicalFrame\": " << meta.state.previousLogicalFrame << ",\n";
        os << "  \"timeSec\": " << meta.state.timeSec << ",\n";
        os << "  \"historyReset\": " << (meta.state.historyReset ? "true" : "false") << ",\n";
        os << "  \"doorOpen\": " << meta.state.doorOpen << ",\n";
        os << "  \"renderExtent\": [" << rw << ", " << rh << "],\n";
        os << "  \"displayExtent\": [" << meta.displayExtent.width << ", " << meta.displayExtent.height << "],\n";
        os << "  \"worldKey\": \"" << FormatHex64(meta.state.worldKey) << "\",\n";
        os << "  \"viewKey\": \"" << FormatHex64(viewKey) << "\",\n";
        os << "  \"physicalStateVersion\": \"" << FormatHex64(meta.state.physicalStateVersion) << "\",\n";
        os << "  \"solver\": \"" << LabSolverName(meta.state.solver) << "\",\n";
        os << "  \"hasPrediction\": " << (meta.state.solver != LabSolverMode::None ? "true" : "false") << ",\n";
        os << "  \"calibrateMode\": " << (meta.calibrateMode ? "true" : "false") << ",\n";
        os << "  \"units\": \"linear_rgb_irradiance_over_pi_before_receiver_albedo\",\n";
        os << "  \"albedoSource\": \"" << (meta.useExactAlbedoById ? "exact_object_id_material" : "gbuffer_r8g8b8a8_unorm") << "\",\n";
        os << "  \"albedoPfmQuantization\": \"R8G8B8A8_UNORM\",\n";
        os << "  \"directPfmFormat\": \"R32G32B32A32_SFLOAT\",\n";
        os << "  \"actualSwitches\": {\n";
        os << "    \"shadows\": " << (meta.appliedSettings.enableShadows ? "true" : "false") << ",\n";
        os << "    \"gtao\": " << (meta.appliedSettings.enableGtao ? "true" : "false") << ",\n";
        os << "    \"ibl\": " << (meta.appliedSettings.enableIbl ? "true" : "false") << ",\n";
        os << "    \"translucency\": " << (meta.appliedSettings.enableTranslucency ? "true" : "false") << ",\n";
        os << "    \"bloom\": " << (meta.appliedSettings.enableBloom ? "true" : "false") << ",\n";
        os << "    \"taa\": " << (meta.appliedSettings.enableTaa ? "true" : "false") << ",\n";
        os << "    \"jitter\": " << ((meta.jitterPixels.x != 0.0f || meta.jitterPixels.y != 0.0f) ? "true" : "false") << ",\n";
        os << "    \"giMode\": " << static_cast<int>(meta.appliedSettings.giMode) << ",\n";
        os << "    \"neuralMode\": " << static_cast<int>(meta.appliedSettings.neuralMode) << ",\n";
        os << "    \"exposure\": " << meta.appliedSettings.exposure << ",\n";
        os << "    \"tonemapMode\": " << static_cast<int>(meta.appliedSettings.tonemapMode) << "\n";
        os << "  },\n";

        os << "  \"camera\": {\n";
        os << "    \"id\": \"" << EscapeJson(meta.state.camera.id) << "\",\n";
        os << "    \"eye\": "; WriteVec3(os, meta.state.camera.eye); os << ",\n";
        os << "    \"target\": "; WriteVec3(os, meta.state.camera.target); os << ",\n";
        os << "    \"up\": "; WriteVec3(os, meta.state.camera.up); os << ",\n";
        os << "    \"fovYDeg\": " << meta.state.camera.fovYDeg << ",\n";
        os << "    \"near\": " << meta.state.camera.nearPlane << ",\n";
        os << "    \"far\": " << meta.state.camera.farPlane << ",\n";
        os << "    \"reversedZ\": true,\n";
        os << "    \"jitterPx\": [" << meta.jitterPixels.x << ", " << meta.jitterPixels.y << "],\n";
        os << "    \"primaryRayMatrix\": \"" << (jitterActive ? "viewProjJittered" : "viewProjUnjittered") << "\",\n";
        os << "    \"matrixOrder\": \"row-major-array-times-column-vector\",\n";
        os << "    \"view\": "; WriteMat4RowMajor(os, meta.view); os << ",\n";
        os << "    \"proj\": "; WriteMat4RowMajor(os, meta.projUnjittered); os << ",\n";
        os << "    \"projJittered\": "; WriteMat4RowMajor(os, meta.projJittered); os << ",\n";
        os << "    \"viewProj\": "; WriteMat4RowMajor(os, meta.viewProjUnjittered); os << ",\n";
        os << "    \"viewProjJittered\": "; WriteMat4RowMajor(os, meta.viewProjJittered); os << ",\n";
        os << "    \"invViewProj\": "; WriteMat4RowMajor(os, meta.invViewProjUnjittered); os << ",\n";
        os << "    \"invViewProjJittered\": "; WriteMat4RowMajor(os, meta.invViewProjJittered); os << ",\n";
        os << "    \"prevViewProj\": "; WriteMat4RowMajor(os, meta.prevViewProjUnjittered); os << "\n";
        os << "  },\n";

        os << "  \"objects\": [\n";
        for (size_t i = 0; i < meta.state.objects.size(); ++i) {
            const auto& o = meta.state.objects[i];
            os << "    {\n";
            os << "      \"id\": " << o.stableId << ",\n";
            os << "      \"name\": \"" << EscapeJson(o.name) << "\",\n";
            os << "      \"type\": \"obb\",\n";
            os << "      \"role\": \"" << EscapeJson(o.role) << "\",\n";
            os << "      \"yawDeg\": " << o.yawDeg << ",\n";
            os << "      \"center\": "; WriteVec3(os, o.center); os << ",\n";
            os << "      \"size\": "; WriteVec3(os, o.fullSize); os << ",\n";
            os << "      \"albedo\": "; WriteVec3(os, o.linearAlbedo); os << ",\n";
            os << "      \"model\": "; WriteMat4RowMajor(os, o.model); os << ",\n";
            os << "      \"prevModel\": "; WriteMat4RowMajor(os, o.prevModel); os << "\n";
            os << "    }" << (i + 1 < meta.state.objects.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        os << "  \"lights\": [\n";
        for (size_t i = 0; i < meta.state.lights.size(); ++i) {
            const auto& l = meta.state.lights[i];
            os << "    {\n";
            os << "      \"id\": \"" << EscapeJson(l.stableId) << "\",\n";
            os << "      \"type\": \"" << (l.type == LabLightType::Spot ? "spot" : "point") << "\",\n";
            os << "      \"position\": "; WriteVec3(os, l.position); os << ",\n";
            os << "      \"axis\": "; WriteVec3(os, l.axis); os << ",\n";
            os << "      \"intensityRgb\": "; WriteVec3(os, l.intensityRgb); os << ",\n";
            os << "      \"softeningSq\": " << l.softeningSq << ",\n";
            os << "      \"innerAngleDeg\": " << l.innerAngleDeg << ",\n";
            os << "      \"outerAngleDeg\": " << l.outerAngleDeg << ",\n";
            os << "      \"innerCos\": " << l.innerCos << ",\n";
            os << "      \"outerCos\": " << l.outerCos << "\n";
            os << "    }" << (i + 1 < meta.state.lights.size() ? "," : "") << "\n";
        }
        os << "  ],\n";

        os << "  \"probes\": [\n";
        for (size_t i = 0; i < meta.state.probes.size(); ++i) {
            const auto& p = meta.state.probes[i];
            os << "    {\n";
            os << "      \"name\": \"" << EscapeJson(p.name) << "\",\n";
            os << "      \"position\": "; WriteVec3(os, p.position); os << ",\n";
            os << "      \"normal\": "; WriteVec3(os, p.normal); os << ",\n";
            os << "      \"surfaceObjectId\": " << p.surfaceObjectId << ",\n";
            os << "      \"attachedToObject\": " << (p.attachedToObject ? "true" : "false") << "\n";
            os << "    }" << (i + 1 < meta.state.probes.size() ? "," : "") << "\n";
        }
        os << "  ]\n";
        os << "}\n";

        if (!FileSystem::WriteTextAtomic(FileSystem::JoinPath(frameDir, "state.json"), os.str())) {
            return false;
        }
    }

    // Optional full GPU image readbacks via backend-agnostic IRhiUploadUtils
    std::vector<uint32_t> idPixels;
    std::vector<float> directRgb;
    std::vector<float> indirectRgb;
    if (captureImages) {
        if (!labPass.HasAllocatedLabTargets()) {
            MNR_LOG_ERROR("LabCapture: LabDirectPass targets not allocated before CaptureFrame!");
            return false;
        }
        device.WaitIdle();
        auto& upload = device.GetUploadUtils();
        const size_t nPx = static_cast<size_t>(rw) * static_cast<size_t>(rh);
        std::vector<uint8_t> raw;

        // 2a. depth.pfm (raw D32_Float, Reversed-Z)
        if (!upload.ReadbackTextureRaw(targets.depth, 4, raw) || raw.size() != nPx * 4) return false;
        std::vector<float> depthF(nPx);
        std::memcpy(depthF.data(), raw.data(), nPx * 4);
        if (!AllFinite(depthF)) { MNR_LOG_ERROR("LabCapture: NaN/Inf in depth.pfm"); return false; }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "depth.pfm"), rw, rh, 1, depthF.data())) return false;

        // 2b. normal.pfm (signed unit world normal from RGBA16F normalRoughness)
        if (!upload.ReadbackTextureRaw(targets.normalRoughness, 8, raw) || raw.size() != nPx * 8) return false;
        std::vector<float> nrmRgb(nPx * 3);
        const uint16_t* nH = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < nPx; ++i) {
            nrmRgb[i * 3 + 0] = HalfToFloat(nH[i * 4 + 0]);
            nrmRgb[i * 3 + 1] = HalfToFloat(nH[i * 4 + 1]);
            nrmRgb[i * 3 + 2] = HalfToFloat(nH[i * 4 + 2]);
        }
        if (!AllFinite(nrmRgb)) { MNR_LOG_ERROR("LabCapture: NaN/Inf in normal.pfm"); return false; }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "normal.pfm"), rw, rh, 3, nrmRgb.data())) return false;

        // 2c. albedo.pfm (linear RGB from R8G8B8A8_Unorm G-Buffer albedo)
        if (!upload.ReadbackTextureRaw(targets.albedo, 4, raw) || raw.size() != nPx * 4) return false;
        std::vector<float> albRgb(nPx * 3);
        for (size_t i = 0; i < nPx; ++i) {
            albRgb[i * 3 + 0] = static_cast<float>(raw[i * 4 + 0]) / 255.0f;
            albRgb[i * 3 + 1] = static_cast<float>(raw[i * 4 + 1]) / 255.0f;
            albRgb[i * 3 + 2] = static_cast<float>(raw[i * 4 + 2]) / 255.0f;
        }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "albedo.pfm"), rw, rh, 3, albRgb.data())) return false;

        // 2d. motion.pfm (xy = unjittered prevUV - currUV, z = 0)
        if (!upload.ReadbackTextureRaw(targets.motionVectors, 8, raw) || raw.size() != nPx * 8) return false;
        std::vector<float> mvRgb(nPx * 3, 0.0f);
        const uint16_t* mH = reinterpret_cast<const uint16_t*>(raw.data());
        for (size_t i = 0; i < nPx; ++i) {
            mvRgb[i * 3 + 0] = HalfToFloat(mH[i * 4 + 0]);
            mvRgb[i * 3 + 1] = HalfToFloat(mH[i * 4 + 1]);
            mvRgb[i * 3 + 2] = 0.0f;
        }
        if (!AllFinite(mvRgb)) { MNR_LOG_ERROR("LabCapture: NaN/Inf in motion.pfm"); return false; }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "motion.pfm"), rw, rh, 3, mvRgb.data())) return false;

        // 2e. id.u32 (little-endian uint32, top-to-bottom row-major, exact 4*W*H bytes)
        if (!upload.ReadbackTextureRaw(labPass.GetObjectIdTexture(), 4, raw) || raw.size() != nPx * 4) return false;
        idPixels.resize(nPx);
        std::memcpy(idPixels.data(), raw.data(), nPx * 4);
        if (!FileSystem::WriteBinaryAtomic(FileSystem::JoinPath(frameDir, "id.u32"), idPixels.data(), nPx * 4)) return false;

        // 2f. direct.pfm (pure FP32 D from RGBA32F)
        if (!upload.ReadbackTextureRaw(labPass.GetDirectTexture(), 16, raw) || raw.size() != nPx * 16) return false;
        directRgb.resize(nPx * 3);
        const float* dF = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < nPx; ++i) {
            directRgb[i * 3 + 0] = dF[i * 4 + 0];
            directRgb[i * 3 + 1] = dF[i * 4 + 1];
            directRgb[i * 3 + 2] = dF[i * 4 + 2];
        }
        if (!AllFinite(directRgb)) { MNR_LOG_ERROR("LabCapture: NaN/Inf in direct.pfm"); return false; }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "direct.pfm"), rw, rh, 3, directRgb.data())) return false;

        // 2g. indirect_raw.pfm (pure FP32 G from RGBA32F; all zero when solver=none)
        if (!upload.ReadbackTextureRaw(labPass.GetIndirectTexture(), 16, raw) || raw.size() != nPx * 16) return false;
        indirectRgb.resize(nPx * 3);
        const float* gF = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < nPx; ++i) {
            indirectRgb[i * 3 + 0] = gF[i * 4 + 0];
            indirectRgb[i * 3 + 1] = gF[i * 4 + 1];
            indirectRgb[i * 3 + 2] = gF[i * 4 + 2];
        }
        if (!AllFinite(indirectRgb)) { MNR_LOG_ERROR("LabCapture: NaN/Inf in indirect_raw.pfm"); return false; }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "indirect_raw.pfm"), rw, rh, 3, indirectRgb.data())) return false;

        // 2h. lit_linear.pfm (pure FP32 Lo = rho*(D+G) from RGBA32F)
        if (!upload.ReadbackTextureRaw(labPass.GetLitLinearTexture(), 16, raw) || raw.size() != nPx * 16) return false;
        std::vector<float> litRgb(nPx * 3);
        const float* lF = reinterpret_cast<const float*>(raw.data());
        for (size_t i = 0; i < nPx; ++i) {
            litRgb[i * 3 + 0] = lF[i * 4 + 0];
            litRgb[i * 3 + 1] = lF[i * 4 + 1];
            litRgb[i * 3 + 2] = lF[i * 4 + 2];
        }
        if (!AllFinite(litRgb)) { MNR_LOG_ERROR("LabCapture: NaN/Inf in lit_linear.pfm"); return false; }
        if (!WritePfmAtomic(FileSystem::JoinPath(frameDir, "lit_linear.pfm"), rw, rh, 3, litRgb.data())) return false;
    }

    // 3. Write probes.json (CPU analytic D + visibility, plus raster ROI status when images captured)
    {
        std::ostringstream os;
        os << std::setprecision(17);
        os << "{\n";
        os << "  \"schemaVersion\": " << kSchemaVersion << ",\n";
        os << "  \"logicalFrame\": " << meta.state.logicalFrame << ",\n";
        os << "  \"worldKey\": \"" << FormatHex64(meta.state.worldKey) << "\",\n";
        os << "  \"solver\": \"" << LabSolverName(meta.state.solver) << "\",\n";
        os << "  \"hasPrediction\": " << (meta.state.solver != LabSolverMode::None ? "true" : "false") << ",\n";
        os << "  \"rhiBackend\": \"" << rhiName << "\",\n";
        os << "  \"backend\": \"LabDirectPass_FP32\",\n";
        os << "  \"probes\": [\n";
        for (size_t i = 0; i < meta.state.probes.size(); ++i) {
            const auto& pr = meta.state.probes[i];
            const auto ana = EvalLabDirectAtPoint(meta.state, pr.position, pr.normal, 1e-5, pr.surfaceObjectId);

            // Project exact world probe into camera UV
            const glm::vec4 clip = meta.viewProjUnjittered * glm::vec4(glm::vec3(pr.position), 1.0f);
            bool inFrustum = false;
            glm::vec2 projUv{0.0f};
            int px = -1, py = -1;
            bool rasterMatched = false;
            glm::dvec3 gpuDirect{0.0};
            if (clip.w > 1e-5f) {
                const glm::vec3 ndc = glm::vec3(clip) / clip.w;
                projUv = glm::vec2(ndc.x * 0.5f + 0.5f, ndc.y * 0.5f + 0.5f);
                if (projUv.x >= 0.0f && projUv.x < 1.0f && projUv.y >= 0.0f && projUv.y < 1.0f &&
                    ndc.z >= 0.0f && ndc.z <= 1.0f) {
                    inFrustum = true;
                    px = std::clamp(static_cast<int>(std::floor(projUv.x * static_cast<float>(rw))), 0, static_cast<int>(rw) - 1);
                    py = std::clamp(static_cast<int>(std::floor(projUv.y * static_cast<float>(rh))), 0, static_cast<int>(rh) - 1);
                    if (captureImages && !idPixels.empty()) {
                        const size_t idx = static_cast<size_t>(py) * rw + static_cast<size_t>(px);
                        if (idPixels[idx] == pr.surfaceObjectId) {
                            rasterMatched = true;
                            gpuDirect = {directRgb[idx * 3 + 0], directRgb[idx * 3 + 1], directRgb[idx * 3 + 2]};
                        }
                    }
                }
            }

            os << "    {\n";
            os << "      \"name\": \"" << EscapeJson(pr.name) << "\",\n";
            os << "      \"position\": "; WriteVec3(os, pr.position); os << ",\n";
            os << "      \"normal\": "; WriteVec3(os, pr.normal); os << ",\n";
            os << "      \"surfaceObjectId\": " << pr.surfaceObjectId << ",\n";
            os << "      \"analyticDirectD\": "; WriteVec3(os, ana.directD); os << ",\n";
            os << "      \"lightVisible\": [";
            for (size_t li = 0; li < ana.lightVisible.size(); ++li) {
                if (li > 0) os << ", ";
                os << (ana.lightVisible[li] ? "true" : "false");
            }
            os << "],\n";
            os << "      \"projectedUv\": [" << projUv.x << ", " << projUv.y << "],\n";
            os << "      \"inFrustum\": " << (inFrustum ? "true" : "false") << ",\n";
            os << "      \"rasterVisibility\": \"" << (!captureImages ? "not_captured" : (rasterMatched ? "visible" : "not_visible")) << "\",\n";
            if (rasterMatched) {
                os << "      \"rasterPixel\": [" << px << ", " << py << "],\n";
                os << "      \"rasterDirectD\": "; WriteVec3(os, gpuDirect); os << ",\n";
            } else {
                os << "      \"rasterPixel\": null,\n";
                os << "      \"rasterDirectD\": null,\n";
            }
            os << "      \"predictedG\": null\n";
            os << "    }" << (i + 1 < meta.state.probes.size() ? "," : "") << "\n";
        }
        os << "  ]\n";
        os << "}\n";

        if (!FileSystem::WriteTextAtomic(FileSystem::JoinPath(frameDir, "probes.json"), os.str())) {
            return false;
        }
    }

    if (outEntry) {
        outEntry->logicalFrame = meta.state.logicalFrame;
        outEntry->previousLogicalFrame = meta.state.previousLogicalFrame;
        outEntry->hasImages = captureImages;
        outEntry->historyReset = meta.state.historyReset;
        outEntry->worldKey = meta.state.worldKey;
        outEntry->viewKey = viewKey;
        outEntry->relDir = relDir;
    }
    return true;
}

bool LabCapture::WriteManifest(const std::string& runDir,
                               const LabFrozenFrameMeta& lastMeta,
                               const std::vector<LabCapturedFrameEntry>& entries,
                               const std::string& cliSummary) {
    if (!FileSystem::EnsureDirectory(runDir)) return false;
    std::ostringstream os;
    os << std::setprecision(17);
    os << "{\n";
    os << "  \"schemaVersion\": " << kSchemaVersion << ",\n";
    os << "  \"complete\": true,\n";
    os << "  \"layoutVersion\": \"" << EscapeJson(lastMeta.state.layoutVersion) << "\",\n";
    os << "  \"scene\": \"DynamicGI_Lab\",\n";
    os << "  \"case\": \"" << EscapeJson(lastMeta.state.caseName) << "\",\n";
    os << "  \"worldSeed\": " << lastMeta.state.worldSeed << ",\n";
    os << "  \"solver\": \"" << LabSolverName(lastMeta.state.solver) << "\",\n";
    os << "  \"hasPrediction\": " << (lastMeta.state.solver != LabSolverMode::None ? "true" : "false") << ",\n";
    os << "  \"calibrateMode\": " << (lastMeta.calibrateMode ? "true" : "false") << ",\n";
    os << "  \"renderExtent\": [" << lastMeta.renderExtent.width << ", " << lastMeta.renderExtent.height << "],\n";
    os << "  \"displayExtent\": [" << lastMeta.displayExtent.width << ", " << lastMeta.displayExtent.height << "],\n";
    os << "  \"units\": \"linear_rgb_irradiance_over_pi_before_receiver_albedo\",\n";
    os << "  \"albedoSource\": \"" << (lastMeta.useExactAlbedoById ? "exact_object_id_material" : "gbuffer_r8g8b8a8_unorm") << "\",\n";
    os << "  \"cli\": \"" << EscapeJson(cliSummary) << "\",\n";
    os << "  \"frameCount\": " << entries.size() << ",\n";
    os << "  \"frames\": [\n";
    for (size_t i = 0; i < entries.size(); ++i) {
        const auto& e = entries[i];
        os << "    {\"logicalFrame\": " << e.logicalFrame
           << ", \"previousLogicalFrame\": " << e.previousLogicalFrame
           << ", \"hasImages\": " << (e.hasImages ? "true" : "false")
           << ", \"historyReset\": " << (e.historyReset ? "true" : "false")
           << ", \"worldKey\": \"" << FormatHex64(e.worldKey) << "\""
           << ", \"viewKey\": \"" << FormatHex64(e.viewKey) << "\""
           << ", \"dir\": \"" << EscapeJson(e.relDir) << "\"}"
           << (i + 1 < entries.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";
    return FileSystem::WriteTextAtomic(FileSystem::JoinPath(runDir, "manifest.json"), os.str());
}

} // namespace mnr
