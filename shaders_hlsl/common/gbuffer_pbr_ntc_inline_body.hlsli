// Shared Zero-Cache NTC-Inline G-Buffer PBR Fragment Body (Cross-Platform HLSL)
// Expects the including shader to provide:
//   void EvalNtcInline(uint matIdx, uint matCount, float2 uv, uint mipLevel, out float3 outAlbSrgb, out float2 outNorXy, out float3 outOrm);
// Uses Set 0 (identical to gbuffer_pbr.frag.hlsl) + Set 1 (7.17 MB unified .mntc latents + shared weights + mat meta).
#ifndef MNR_GBUFFER_PBR_NTC_INLINE_BODY_HLSLI
#define MNR_GBUFFER_PBR_NTC_INLINE_BODY_HLSLI

#include "common/scene_common.hlsli"

struct NtcMaterialMetaGpu {
    uint4  gridOffsets; // x=g0Off, y=g1Off, z=g2Off, w=gridConfig
    float4 outScale0;
    float4 outScale1;
    float4 outBias0;
    float4 outBias1;
};

MNR_BIND(0, 0) cbuffer FrameUBO { FrameUniforms uFrame; };
MNR_BIND(1, 0) StructuredBuffer<ObjectData> uObjects;
MNR_BIND(2, 0) Texture2D<float4>            uShadowMap;
MNR_BIND(3, 0) Texture2DArray<float4>       uRefAlbedoArray;
MNR_BIND(4, 0) Texture2DArray<float4>       uRefNormalArray;
MNR_BIND(5, 0) Texture2DArray<float4>       uRefOrmArray;
MNR_BIND(6, 0) SamplerState                 uRepeatSampler;
MNR_BIND(7, 0) SamplerComparisonState       uShadowSampler;
MNR_BIND(8, 0) Texture2D<float4>            uTextures[9];

MNR_BIND(0, 1) StructuredBuffer<uint>               uLatents;
MNR_BIND(1, 1) StructuredBuffer<float4>             uW4;
MNR_BIND(2, 1) StructuredBuffer<NtcMaterialMetaGpu> uNtcMats;

MNR_PUSH_CONST struct DrawPush {
    uint objectIndex;
    uint forceRef;
} uDraw;

struct PsIn {
    [[vk::location(0)]] float3 inWorldPos           : TEXCOORD0;
    [[vk::location(1)]] float3 inWorldNormal        : TEXCOORD1;
    [[vk::location(2)]] float2 inUv                 : TEXCOORD2;
    [[vk::location(3)]] float4 inVertColor          : COLOR0;
    [[vk::location(4)]] float4 inCurrClipUnjittered : TEXCOORD3;
    [[vk::location(5)]] float4 inPrevClipUnjittered : TEXCOORD4;
    [[vk::location(6)]] nointerpolation uint inObjectIndex : TEXCOORD5;
    [[vk::location(7)]] float2 inUv2                : TEXCOORD6;
    [[vk::location(8)]] float4 inWorldTangent       : TEXCOORD7;
};

struct PsOut {
    [[vk::location(0)]] float4 outSceneColor      : SV_Target0;
    [[vk::location(1)]] float4 outAlbedo          : SV_Target1;
    [[vk::location(2)]] float4 outNormalRoughness : SV_Target2;
    [[vk::location(3)]] float4 outMotionVector    : SV_Target3;
};

uint ReadNtcByte(uint byteOff) {
    return (uLatents[byteOff >> 2u] >> ((byteOff & 3u) * 8u)) & 0xFFu;
}

float4 SampleTexByIndex(int idx, float2 uv, float mipBias) {
    if (idx == 1) return uTextures[1].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 2) return uTextures[2].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 3) return uTextures[3].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 4) return uTextures[4].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 5) return uTextures[5].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 6) return uTextures[6].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 7) return uTextures[7].SampleBias(uRepeatSampler, uv, mipBias);
    if (idx == 8) return uTextures[8].SampleBias(uRepeatSampler, uv, mipBias);
    return uTextures[0].SampleBias(uRepeatSampler, uv, mipBias);
}

float SampleShadowPCF(float3 worldPos, float3 N, float3 L) {
    if (uFrame.mipAndSceneParams.z < 0.5) return 1.0;
    float NdotL = max(dot(N, L), 0.0);
    float3 biasedPos = worldPos + N * (uFrame.shadowTexelSize.z * (1.0 - NdotL * 0.65));
    float4 lightClip = mul(uFrame.lightViewProj, float4(biasedPos, 1.0));
    float3 proj = lightClip.xyz / max(lightClip.w, 1e-5);
    float2 uv = proj.xy * 0.5 + 0.5;
    float depth = proj.z - uFrame.mipAndSceneParams.w;
    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }
    float2 texel = uFrame.shadowTexelSize.xy;
    float sum = uShadowMap.SampleCmpLevelZero(uShadowSampler, uv, depth) * 0.4;
    sum += uShadowMap.SampleCmpLevelZero(uShadowSampler, uv + float2(-0.75, -0.75) * texel, depth) * 0.15;
    sum += uShadowMap.SampleCmpLevelZero(uShadowSampler, uv + float2( 0.75, -0.75) * texel, depth) * 0.15;
    sum += uShadowMap.SampleCmpLevelZero(uShadowSampler, uv + float2(-0.75,  0.75) * texel, depth) * 0.15;
    sum += uShadowMap.SampleCmpLevelZero(uShadowSampler, uv + float2( 0.75,  0.75) * texel, depth) * 0.15;
    return sum;
}

void EvalNtcInline(uint matIdx, uint matCount, float2 uv, uint mipLevel, out float3 outAlbSrgb, out float2 outNorXy, out float3 outOrm);

PsOut main(PsIn i) {
    ObjectData obj = uObjects[i.inObjectIndex];
    int texIdx = int(obj.pbrParams.w + 0.5);
    int pbrArrayIdx = int(floor(obj.extraParams.x + 0.5));
    float mipBias = uFrame.mipAndSceneParams.x;

    float3 N = (dot(i.inWorldNormal, i.inWorldNormal) > 1e-8) ? normalize(i.inWorldNormal) : float3(0.0, 1.0, 0.0);
    float3 albedo = obj.baseColor.rgb * i.inVertColor.rgb;
    float roughness = clamp(obj.pbrParams.x, 0.05, 1.0);
    float metallic = clamp(obj.pbrParams.y, 0.0, 1.0);
    float emissive = obj.pbrParams.z;
    float matAo = 1.0;

    bool texErrorView = uFrame.texCompareParams.z > 0.5;
    float3 compressionErrHeat = float3(0.0, 0.0, 0.0);

    // Compute hardware screen-space UV derivative LOD BEFORE any non-uniform control flow
    float2 duvdx = ddx(i.inUv) * 1024.0;
    float2 duvdy = ddy(i.inUv) * 1024.0;
    float rho = max(length(duvdx), length(duvdy));
    float lod = clamp(log2(max(rho, 1.0)) + mipBias, 0.0, 2.0);
    uint inlineMip = uint(clamp(floor(lod + 0.5), 0.0, 2.0));

    if (pbrArrayIdx >= 0) {
        float3 uvw = float3(i.inUv, float(pbrArrayIdx));
        bool useRef = (uDraw.forceRef != 0u);

        float3 sampleAlb;
        float3 sampleNor;
        float3 sampleOrm;

        if (useRef) {
            sampleAlb = uRefAlbedoArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
            float2 refNorXy = uRefNormalArray.SampleBias(uRepeatSampler, uvw, mipBias).xy * 2.0 - 1.0;
            sampleNor = float3(refNorXy, sqrt(max(1.0 - dot(refNorXy, refNorXy), 0.0025)));
            sampleOrm = uRefOrmArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
        } else {
            float3 inlineAlbSrgb;
            float2 inlineNorXy;
            float3 inlineOrm;
            uint ntcMatCount = max(uint(obj.extraParams.z + 0.5), 1u);
            EvalNtcInline(uint(pbrArrayIdx), ntcMatCount, i.inUv, inlineMip, inlineAlbSrgb, inlineNorXy, inlineOrm);
            sampleAlb = SrgbToLinear(inlineAlbSrgb);
            sampleNor = float3(inlineNorXy, sqrt(max(1.0 - dot(inlineNorXy, inlineNorXy), 0.0025)));
            sampleOrm = inlineOrm;

            if (texErrorView) {
                float3 refAlb = uRefAlbedoArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
                float2 refNorXy = uRefNormalArray.SampleBias(uRepeatSampler, uvw, mipBias).xy * 2.0 - 1.0;
                float3 refNor = float3(refNorXy, sqrt(max(1.0 - dot(refNorXy, refNorXy), 0.0025)));
                float3 refOrm = uRefOrmArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
                float3 dAlb = abs(inlineAlbSrgb - LinearToSrgb(max(refAlb, float3(0.0, 0.0, 0.0))));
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

        float3 T = i.inWorldTangent.xyz - N * dot(N, i.inWorldTangent.xyz);
        if (dot(T, T) > 1e-6) {
            T = normalize(T);
            float3 B = cross(N, T) * i.inWorldTangent.w;
            float nStr = max(0.0, obj.extraParams.y * uFrame.texCompareParams.w);
            float3 tsN = normalize(float3(sampleNor.xy * nStr, max(sampleNor.z, 0.05)));
            N = normalize(T * tsN.x + B * tsN.y + N * tsN.z);
        }
    } else {
        float3 texCol = SampleTexByIndex(texIdx, i.inUv, mipBias).rgb;
        albedo *= texCol;
    }

    float3 toCam = uFrame.cameraPosTime.xyz - i.inWorldPos;
    float3 V = (dot(toCam, toCam) > 1e-8) ? normalize(toCam) : N;
    float3 Lo = float3(0.0, 0.0, 0.0);
    float3 ambient = float3(0.0, 0.0, 0.0);

    // Static Calibrated 3-Point Look-Dev Studio Lighting (matches gbuffer_pbr.frag lightingProfile == 3 1:1!)
    float3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
    float3 sunRad = uFrame.sunColorAndHour.rgb * uFrame.sunDirIntensity.w;
    if (dot(sunRad, sunRad) > 1e-5) {
        float shadow = SampleShadowPCF(i.inWorldPos, N, sunDir);
        Lo = EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
    }
    float3 toL1 = float3(5.2, 4.0, 4.2) - i.inWorldPos;
    float dist1 = length(toL1);
    Lo += EvalPbrLight(N, V, toL1 / max(dist1, 1e-3), float3(1.15, 0.98, 0.82) * (16.0 / (dist1 * dist1 + 2.5)), albedo, roughness, metallic);
    float3 toL2 = float3(-5.2, 3.6, 4.0) - i.inWorldPos;
    float dist2 = length(toL2);
    Lo += EvalPbrLight(N, V, toL2 / max(dist2, 1e-3), float3(0.72, 0.88, 1.15) * (14.0 / (dist2 * dist2 + 2.5)), albedo, roughness, metallic);

    float3 skyCol = uFrame.skyColorAndFactor.rgb;
    float3 groundCol = float3(0.06, 0.06, 0.065) + sunRad * 0.035;
    float3 diffuseEnv = lerp(groundCol, skyCol, N.y * 0.5 + 0.5);
    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float3 F = FresnelSchlick(max(dot(N, V), 0.0), F0);
    ambient = (1.0 - F) * (1.0 - metallic) * diffuseEnv * albedo;

    ambient *= uFrame.shadowTexelSize.w * matAo;
    float3 color = ambient + Lo + albedo * emissive;
    if (texErrorView) {
        color = (pbrArrayIdx >= 0) ? compressionErrHeat : float3(0.04, 0.05, 0.08);
    }

    float2 motion = float2(2.0, 2.0);
    if (i.inCurrClipUnjittered.w > 1e-4 && i.inPrevClipUnjittered.w > 1e-4) {
        float2 currUv = (i.inCurrClipUnjittered.xy / i.inCurrClipUnjittered.w) * 0.5 + 0.5;
        float2 prevUv = (i.inPrevClipUnjittered.xy / i.inPrevClipUnjittered.w) * 0.5 + 0.5;
        motion = prevUv - currUv;
    }

    float emissiveMask = clamp(emissive * 0.5, 0.0, 1.0);
    PsOut o;
    o.outSceneColor = float4(color, emissiveMask);
    o.outAlbedo = float4(albedo, metallic);
    o.outNormalRoughness = float4(N, roughness);
    o.outMotionVector = float4(motion, i.inUv2);
    return o;
}

#endif // MNR_GBUFFER_PBR_NTC_INLINE_BODY_HLSLI
