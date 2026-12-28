// Shared Zero-Cache NTC-Inline G-Buffer PBR Fragment Body
// Expects the including shader to provide:
//   void EvalNtcInline(uint matIdx, vec2 uv, uint mipLevel, out vec3 outAlbSrgb, out vec2 outNorXy, out vec3 outOrm);
// Uses Set 0 (identical to gbuffer_pbr.frag) + Set 1 (7.17 MB unified .mntc latents + shared weights + mat meta).

#include "common/scene_common.glsl"

layout(location = 0) in vec3 inWorldPos;
layout(location = 1) in vec3 inWorldNormal;
layout(location = 2) in vec2 inUv;
layout(location = 3) in vec4 inVertColor;
layout(location = 4) in vec4 inCurrClipUnjittered;
layout(location = 5) in vec4 inPrevClipUnjittered;
layout(location = 6) flat in uint inObjectIndex;
layout(location = 7) in vec2 inUv2;
layout(location = 8) in vec4 inWorldTangent;

struct ObjectData {
    mat4 model;
    mat4 prevModel;
    vec4 baseColor;
    vec4 pbrParams;
    vec4 extraParams;
};

struct NtcMaterialMetaGpu {
    uvec4 gridOffsets; // x=g0Off, y=g1Off, z=g2Off, w=gridConfig
    vec4 outScale0;
    vec4 outScale1;
    vec4 outBias0;
    vec4 outBias1;
};

layout(set = 0, binding = 0) uniform FrameUBO { FrameUniforms uFrame; };
layout(set = 0, binding = 1) uniform sampler2D uTextures[9];
layout(std430, set = 0, binding = 2) readonly buffer ObjectSSBO { ObjectData uObjects[]; };
layout(set = 0, binding = 3) uniform sampler2DShadow uShadowMap;
layout(set = 0, binding = 4) uniform sampler2DArray uPbrAlbedoArray;
layout(set = 0, binding = 5) uniform sampler2DArray uPbrNormalArray;
layout(set = 0, binding = 6) uniform sampler2DArray uPbrOrmArray;
layout(set = 0, binding = 7) uniform sampler2DArray uRefAlbedoArray;
layout(set = 0, binding = 8) uniform sampler2DArray uRefNormalArray;
layout(set = 0, binding = 9) uniform sampler2DArray uRefOrmArray;

layout(std430, set = 1, binding = 0) readonly buffer NtcLatentBuffer { uint uLatents[]; };
layout(std430, set = 1, binding = 1) readonly buffer NtcWeightBuffer { vec4 uW4[]; };
layout(std430, set = 1, binding = 2) readonly buffer NtcMatMetaBuffer { NtcMaterialMetaGpu uNtcMats[]; };

layout(push_constant) uniform DrawPush {
    uint objectIndex;
    uint forceRef;
} uDraw;

layout(location = 0) out vec4 outSceneColor;
layout(location = 1) out vec4 outAlbedo;
layout(location = 2) out vec4 outNormalRoughness;
layout(location = 3) out vec4 outMotionVector;

const float PI = 3.14159265359;

uint ReadNtcByte(uint byteOff) {
    return (uLatents[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

float DistributionGGX(float NdotH, float roughness) {
    float a = roughness * roughness;
    float a2 = a * a;
    float d = (NdotH * NdotH) * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-5);
}

float GeometrySchlickGGX(float NdotV, float roughness) {
    float r = roughness + 1.0;
    float k = (r * r) / 8.0;
    return NdotV / max(NdotV * (1.0 - k) + k, 1e-5);
}

float GeometrySmith(float NdotV, float NdotL, float roughness) {
    return GeometrySchlickGGX(NdotV, roughness) * GeometrySchlickGGX(NdotL, roughness);
}

vec3 FresnelSchlick(float cosTheta, vec3 F0) {
    return F0 + (1.0 - F0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

vec3 EvalPbrLight(vec3 N, vec3 V, vec3 L, vec3 radiance, vec3 albedo, float roughness, float metallic) {
    float NdotL = max(dot(N, L), 0.0);
    if (NdotL <= 0.0) return vec3(0.0);
    vec3 h = V + L;
    vec3 H = (dot(h, h) > 1e-8) ? normalize(h) : N;
    float NdotV = max(dot(N, V), 1e-4);
    float NdotH = max(dot(N, H), 0.0);
    float HdotV = max(dot(H, V), 0.0);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    float D = DistributionGGX(NdotH, roughness);
    float G = GeometrySmith(NdotV, NdotL, roughness);
    vec3 F = FresnelSchlick(HdotV, F0);
    vec3 spec = (D * G * F) / max(4.0 * NdotV * NdotL, 1e-4);
    vec3 kD = (vec3(1.0) - F) * (1.0 - metallic);
    return (kD * albedo / PI + spec) * radiance * NdotL;
}

vec4 SampleTexByIndex(int idx, vec2 uv, float mipBias) {
    if (idx == 1) return texture(uTextures[1], uv, mipBias);
    if (idx == 2) return texture(uTextures[2], uv, mipBias);
    if (idx == 3) return texture(uTextures[3], uv, mipBias);
    if (idx == 4) return texture(uTextures[4], uv, mipBias);
    if (idx == 5) return texture(uTextures[5], uv, mipBias);
    if (idx == 6) return texture(uTextures[6], uv, mipBias);
    if (idx == 7) return texture(uTextures[7], uv, mipBias);
    if (idx == 8) return texture(uTextures[8], uv, mipBias);
    return texture(uTextures[0], uv, mipBias);
}

float SampleShadowPCF(vec3 worldPos, vec3 N, vec3 L) {
    if (uFrame.mipAndSceneParams.z < 0.5) return 1.0;
    float NdotL = max(dot(N, L), 0.0);
    vec3 biasedPos = worldPos + N * (uFrame.shadowTexelSize.z * (1.0 - NdotL * 0.65));
    vec4 lightClip = uFrame.lightViewProj * vec4(biasedPos, 1.0);
    vec3 proj = lightClip.xyz / max(lightClip.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    float depth = proj.z - uFrame.mipAndSceneParams.w;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    vec2 texel = uFrame.shadowTexelSize.xy;
    float sum = texture(uShadowMap, vec3(uv, depth)) * 0.4;
    sum += texture(uShadowMap, vec3(uv + vec2(-0.75, -0.75) * texel, depth)) * 0.15;
    sum += texture(uShadowMap, vec3(uv + vec2( 0.75, -0.75) * texel, depth)) * 0.15;
    sum += texture(uShadowMap, vec3(uv + vec2(-0.75,  0.75) * texel, depth)) * 0.15;
    sum += texture(uShadowMap, vec3(uv + vec2( 0.75,  0.75) * texel, depth)) * 0.15;
    return sum;
}

void EvalNtcInline(uint matIdx, vec2 uv, uint mipLevel, out vec3 outAlbSrgb, out vec2 outNorXy, out vec3 outOrm);

void main() {
    ObjectData obj = uObjects[inObjectIndex];
    int texIdx = int(obj.pbrParams.w + 0.5);
    int pbrArrayIdx = int(floor(obj.extraParams.x + 0.5));
    float mipBias = uFrame.mipAndSceneParams.x;

    vec3 N = (dot(inWorldNormal, inWorldNormal) > 1e-8) ? normalize(inWorldNormal) : vec3(0.0, 1.0, 0.0);
    vec3 albedo = obj.baseColor.rgb * inVertColor.rgb;
    float roughness = clamp(obj.pbrParams.x, 0.05, 1.0);
    float metallic = clamp(obj.pbrParams.y, 0.0, 1.0);
    float emissive = obj.pbrParams.z;
    float matAo = 1.0;

    bool texErrorView = uFrame.texCompareParams.z > 0.5;
    vec3 compressionErrHeat = vec3(0.0);

    // Compute hardware screen-space UV derivative LOD BEFORE any non-uniform control flow
    vec2 duvdx = dFdx(inUv) * 1024.0;
    vec2 duvdy = dFdy(inUv) * 1024.0;
    float rho = max(length(duvdx), length(duvdy));
    float lod = clamp(log2(max(rho, 1.0)) + mipBias, 0.0, 2.0);
    uint inlineMip = uint(clamp(floor(lod + 0.5), 0.0, 2.0));

    if (pbrArrayIdx >= 0) {
        vec3 uvw = vec3(inUv, float(pbrArrayIdx));
        bool useRef = (uDraw.forceRef != 0u);

        vec3 sampleAlb;
        vec3 sampleNor;
        vec3 sampleOrm;

        if (useRef) {
            sampleAlb = texture(uRefAlbedoArray, uvw, mipBias).rgb;
            vec2 refNorXy = texture(uRefNormalArray, uvw, mipBias).xy * 2.0 - 1.0;
            sampleNor = vec3(refNorXy, sqrt(max(1.0 - dot(refNorXy, refNorXy), 0.0025)));
            sampleOrm = texture(uRefOrmArray, uvw, mipBias).rgb;
        } else {
            vec3 inlineAlbSrgb;
            vec2 inlineNorXy;
            vec3 inlineOrm;
            EvalNtcInline(uint(pbrArrayIdx), inUv, inlineMip, inlineAlbSrgb, inlineNorXy, inlineOrm);
            sampleAlb = SrgbToLinear(inlineAlbSrgb);
            sampleNor = vec3(inlineNorXy, sqrt(max(1.0 - dot(inlineNorXy, inlineNorXy), 0.0025)));
            sampleOrm = inlineOrm;

            if (texErrorView) {
                vec3 refAlb = texture(uRefAlbedoArray, uvw, mipBias).rgb;
                vec2 refNorXy = texture(uRefNormalArray, uvw, mipBias).xy * 2.0 - 1.0;
                vec3 refNor = vec3(refNorXy, sqrt(max(1.0 - dot(refNorXy, refNorXy), 0.0025)));
                vec3 refOrm = texture(uRefOrmArray, uvw, mipBias).rgb;
                vec3 dAlb = abs(inlineAlbSrgb - LinearToSrgb(max(refAlb, vec3(0.0))));
                float norErr = length(normalize(sampleNor) - normalize(refNor)) * 0.5;
                float ormErr = length(sampleOrm - refOrm);
                float combined = length(dAlb) + norErr * 0.85 + ormErr * 0.65;
                compressionErrHeat = HeatColor(combined * 10.0);
            }
        }

        albedo *= sampleAlb;
        matAo = clamp(sampleOrm.r, 0.05, 1.0);
        roughness = clamp(sampleOrm.g, 0.04, 1.0);
        metallic = clamp(sampleOrm.b, 0.0, 1.0);

        vec3 T = inWorldTangent.xyz - N * dot(N, inWorldTangent.xyz);
        if (dot(T, T) > 1e-6) {
            T = normalize(T);
            vec3 B = cross(N, T) * inWorldTangent.w;
            float nStr = max(0.0, obj.extraParams.y * uFrame.texCompareParams.w);
            vec3 tsN = normalize(vec3(sampleNor.xy * nStr, max(sampleNor.z, 0.05)));
            N = normalize(T * tsN.x + B * tsN.y + N * tsN.z);
        }
    } else {
        vec3 texCol = SampleTexByIndex(texIdx, inUv, mipBias).rgb;
        albedo *= texCol;
    }

    vec3 toCam = uFrame.cameraPosTime.xyz - inWorldPos;
    vec3 V = (dot(toCam, toCam) > 1e-8) ? normalize(toCam) : N;
    vec3 Lo = vec3(0.0);
    vec3 ambient = vec3(0.0);

    // Static Calibrated 3-Point Look-Dev Studio Lighting (matches gbuffer_pbr.frag lightingProfile == 3 1:1!)
    vec3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
    vec3 sunRad = uFrame.sunColorAndHour.rgb * uFrame.sunDirIntensity.w;
    if (dot(sunRad, sunRad) > 1e-5) {
        float shadow = SampleShadowPCF(inWorldPos, N, sunDir);
        Lo = EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
    }
    vec3 toL1 = vec3(5.2, 4.0, 4.2) - inWorldPos;
    float dist1 = length(toL1);
    Lo += EvalPbrLight(N, V, toL1 / max(dist1, 1e-3), vec3(1.15, 0.98, 0.82) * (16.0 / (dist1 * dist1 + 2.5)), albedo, roughness, metallic);
    vec3 toL2 = vec3(-5.2, 3.6, 4.0) - inWorldPos;
    float dist2 = length(toL2);
    Lo += EvalPbrLight(N, V, toL2 / max(dist2, 1e-3), vec3(0.72, 0.88, 1.15) * (14.0 / (dist2 * dist2 + 2.5)), albedo, roughness, metallic);

    vec3 skyCol = uFrame.skyColorAndFactor.rgb;
    vec3 groundCol = vec3(0.06, 0.06, 0.065) + sunRad * 0.035;
    vec3 diffuseEnv = mix(groundCol, skyCol, N.y * 0.5 + 0.5);
    vec3 F0 = mix(vec3(0.04), albedo, metallic);
    vec3 F = FresnelSchlick(max(dot(N, V), 0.0), F0);
    ambient = (1.0 - F) * (1.0 - metallic) * diffuseEnv * albedo;

    ambient *= uFrame.shadowTexelSize.w * matAo;
    vec3 color = ambient + Lo + albedo * emissive;
    if (texErrorView) {
        color = (pbrArrayIdx >= 0) ? compressionErrHeat : vec3(0.04, 0.05, 0.08);
    }

    vec2 motion = vec2(2.0, 2.0);
    if (inCurrClipUnjittered.w > 1e-4 && inPrevClipUnjittered.w > 1e-4) {
        vec2 currUv = (inCurrClipUnjittered.xy / inCurrClipUnjittered.w) * 0.5 + 0.5;
        vec2 prevUv = (inPrevClipUnjittered.xy / inPrevClipUnjittered.w) * 0.5 + 0.5;
        motion = prevUv - currUv;
    }

    float emissiveMask = clamp(emissive * 0.5, 0.0, 1.0);
    outSceneColor = vec4(color, emissiveMask);
    outAlbedo = vec4(albedo, metallic);
    outNormalRoughness = vec4(N, roughness);
    outMotionVector = vec4(motion, inUv2);
}
