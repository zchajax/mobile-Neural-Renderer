#include "common/scene_common.hlsli"

MNR_BIND(0, 0) cbuffer FrameUBO {
    FrameUniforms uFrame;
};

// Strictly 9 + 1 shadow + 3 active PBR arrays + 3 ref PBR arrays = 16 sampled images + 2 samplers (Vulkan 1.1 floor!)
// Descriptor array uTextures[9] is placed LAST (binding 11 -> Metal [[id(11..19)]]) so zero Metal Argument Buffer IDs overlap!
MNR_BIND(1, 0)  StructuredBuffer<ObjectData> uObjects;
MNR_BIND(2, 0)  Texture2D<float4>            uShadowMap;
MNR_BIND(3, 0)  Texture2DArray<float4>       uPbrAlbedoArray;
MNR_BIND(4, 0)  Texture2DArray<float4>       uPbrNormalArray;
MNR_BIND(5, 0)  Texture2DArray<float4>       uPbrOrmArray;
MNR_BIND(6, 0)  Texture2DArray<float4>       uRefAlbedoArray;
MNR_BIND(7, 0)  Texture2DArray<float4>       uRefNormalArray;
MNR_BIND(8, 0)  Texture2DArray<float4>       uRefOrmArray;
MNR_BIND(9, 0)  SamplerState                 uRepeatSampler;
MNR_BIND(10, 0) SamplerComparisonState       uShadowSampler;
MNR_BIND(11, 0) Texture2D<float4>            uTextures[9];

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

// MRT outputs matching UE-style research G-Buffer
struct PsOut {
    [[vk::location(0)]] float4 outSceneColor      : SV_Target0; // Linear HDR lit color
    [[vk::location(1)]] float4 outAlbedo          : SV_Target1; // rgb = albedo, a = metallic
    [[vk::location(2)]] float4 outNormalRoughness : SV_Target2; // xyz = world normal, w = roughness
    [[vk::location(3)]] float4 outMotionVector    : SV_Target3; // xy = prevUV - currUV (unjittered), zw = Lightmap UV2 or (-1,-1)
};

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

// Mobile-friendly 5-tap hardware PCF shadow filter (D16_UNORM + normal-offset bias)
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

    bool texErrorView = (uDraw.forceRef == 0u) && (uFrame.texCompareParams.z > 0.5);
    float3 compressionErrHeat = float3(0.0, 0.0, 0.0);

    if (pbrArrayIdx >= 0) {
        float3 uvw = float3(i.inUv, float(pbrArrayIdx));
        bool useRef = (uDraw.forceRef != 0u);

        float3 activeAlb = float3(1.0, 1.0, 1.0);
        float3 activeNor = float3(0.0, 0.0, 1.0);
        float3 activeOrm = float3(1.0, 0.5, 0.0);
        if (!useRef || texErrorView) {
            activeAlb = uPbrAlbedoArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
            float2 activeNorXy = uPbrNormalArray.SampleBias(uRepeatSampler, uvw, mipBias).xy * 2.0 - 1.0;
            activeNor = float3(activeNorXy, sqrt(max(1.0 - dot(activeNorXy, activeNorXy), 0.0025)));
            activeOrm = uPbrOrmArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
        }

        float3 sampleAlb = activeAlb;
        float3 sampleNor = activeNor;
        float3 sampleOrm = activeOrm;

        if (useRef || texErrorView) {
            float3 refAlb = uRefAlbedoArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
            float2 refNorXy = uRefNormalArray.SampleBias(uRepeatSampler, uvw, mipBias).xy * 2.0 - 1.0;
            float3 refNor = float3(refNorXy, sqrt(max(1.0 - dot(refNorXy, refNorXy), 0.0025)));
            float3 refOrm = uRefOrmArray.SampleBias(uRepeatSampler, uvw, mipBias).rgb;
            if (useRef) {
                sampleAlb = refAlb;
                sampleNor = refNor;
                sampleOrm = refOrm;
            }
            if (texErrorView) {
                float3 dAlb = abs(LinearToSrgb(max(activeAlb, float3(0.0, 0.0, 0.0))) - LinearToSrgb(max(refAlb, float3(0.0, 0.0, 0.0))));
                float3 na = normalize(activeNor);
                float3 nr = normalize(refNor);
                float norErr = length(na - nr) * 0.5;
                float ormErr = length(activeOrm - refOrm);
                float combined = length(dAlb) + norErr * 0.85 + ormErr * 0.65;
                compressionErrHeat = HeatColor(combined * 10.0);
            }
        }

        albedo *= sampleAlb;
        matAo = clamp(sampleOrm.r, 0.05, 1.0);
        roughness = clamp(sampleOrm.g, 0.04, 1.0);
        metallic = clamp(sampleOrm.b, 0.0, 1.0);

        // Gram-Schmidt orthonormal tangent frame (OpenGL +Y tangent normal map)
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
    float t = uFrame.cameraPosTime.w;
    int lightingProfile = int(uFrame.mipAndSceneParams.y + 0.5);

    float3 Lo = float3(0.0, 0.0, 0.0);
    float3 ambient = float3(0.0, 0.0, 0.0);

    if (lightingProfile == 1) {
        // Cornell Box Indoor GI lighting profile: ceiling area light + directional key shadow
        float3 areaPos = float3(0.0, 4.95, -0.1);
        float3 toArea = areaPos - i.inWorldPos;
        float distA = length(toArea);
        float3 L = toArea / max(distA, 1e-3);
        float areaFacing = clamp(dot(float3(0.0, -1.0, 0.0), -L), 0.15, 1.0);
        float shadow = lerp(0.22, 1.0, SampleShadowPCF(i.inWorldPos, N, normalize(uFrame.sunDirIntensity.xyz)));
        Lo += EvalPbrLight(N, V, L, float3(2.9, 2.75, 2.45) * areaFacing * (18.0 / (distA * distA + 1.5)), albedo, roughness, metallic) * shadow;

        // Moving warm GI probe orb light
        float3 probePos = float3(1.25 * cos(t * 0.75), 3.4 + 0.22 * sin(t * 1.5), 1.25 * sin(t * 0.75));
        float3 toP = probePos - i.inWorldPos;
        float distP = length(toP);
        Lo += EvalPbrLight(N, V, toP / max(distP, 1e-3), float3(1.1, 0.85, 0.55) * (4.5 / (distP * distP + 0.8)), albedo, roughness, metallic);

        ambient = float3(0.06, 0.06, 0.065) * albedo;
    } else if (lightingProfile == 2) {
        // Sponza Atrium lighting profile: physical TOD sunlit nave + all 4 corridor lanterns
        float3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
        float3 sunRad = uFrame.sunColorAndHour.rgb;
        if (dot(sunRad, sunRad) > 1e-5) {
            float shadow = SampleShadowPCF(i.inWorldPos, N, sunDir);
            Lo += EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
        }

        const float3 lanterns[4] = {
            float3(-4.0, 1.7, -2.4),
            float3(-1.2, 1.7,  2.4),
            float3( 1.6, 1.7, -2.4),
            float3( 4.4, 1.7,  2.4)
        };
        [unroll]
        for (int li = 0; li < 4; ++li) {
            float3 toL = lanterns[li] - i.inWorldPos;
            float dL = length(toL);
            Lo += EvalPbrLight(N, V, toL / max(dL, 1e-3), float3(1.35, 0.72, 0.28) * (2.6 / (dL * dL + 0.8)), albedo, roughness, metallic);
        }
        float3 orbPos = float3(2.6 * cos(t * 0.9), 1.75 + 0.22 * sin(t * 1.8), 2.6 * sin(t * 0.9));
        float3 toO = orbPos - i.inWorldPos;
        float dO = length(toO);
        Lo += EvalPbrLight(N, V, toO / max(dO, 1e-3), float3(0.35, 0.75, 1.35) * (2.8 / (dO * dO + 1.0)), albedo, roughness, metallic);

        float atriumMask = smoothstep(4.6, 2.4, abs(i.inWorldPos.z));
        float3 skyCol = uFrame.skyColorAndFactor.rgb * 1.35 * lerp(0.42, 1.0, atriumMask);
        float3 groundCol = float3(0.06, 0.045, 0.035) + sunRad * 0.042;
        ambient = lerp(groundCol, skyCol, N.y * 0.5 + 0.5) * albedo * (1.0 - metallic * 0.7);
    } else if (lightingProfile == 3) {
        // Static Calibrated 3-Point Look-Dev Studio Lighting (Texture Compression Lab — ZERO time-varying lights!)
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
    } else if (lightingProfile == 4) {
        // DynamicGI_Lab calibrated G-Buffer pass: zero legacy sun/sky/ambient/specular;
        // LabDirectPass evaluates exact Lambert direct lighting D and writes Lo = rho*(D+G).
        Lo = float3(0.0, 0.0, 0.0);
        ambient = float3(0.0, 0.0, 0.0);
    } else {
        // Default Studio / NSS / Material Gallery PBR lighting + directional shadow map (TOD-aware!)
        float3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
        float3 sunRad = uFrame.sunColorAndHour.rgb * uFrame.sunDirIntensity.w;
        if (dot(sunRad, sunRad) > 1e-5) {
            float shadow = SampleShadowPCF(i.inWorldPos, N, sunDir);
            Lo = EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
        }

        float3 pLight1 = float3(3.2 * cos(t * 0.7), 3.4, 2.5 * sin(t * 0.7));
        float3 toL1 = pLight1 - i.inWorldPos;
        float dist1 = length(toL1);
        Lo += EvalPbrLight(N, V, toL1 / max(dist1, 1e-3), float3(1.4, 0.85, 0.55) * (12.0 / (dist1 * dist1 + 1.0)), albedo, roughness, metallic);

        float3 pLight2 = float3(-3.0, 2.8, 2.6);
        float3 toL2 = pLight2 - i.inWorldPos;
        float dist2 = length(toL2);
        Lo += EvalPbrLight(N, V, toL2 / max(dist2, 1e-3), float3(0.45, 0.75, 1.35) * (10.0 / (dist2 * dist2 + 1.0)), albedo, roughness, metallic);

        float3 skyCol = uFrame.skyColorAndFactor.rgb;
        float3 groundCol = float3(0.05, 0.045, 0.045) + sunRad * 0.032;
        float3 diffuseEnv = lerp(groundCol, skyCol, N.y * 0.5 + 0.5);
        float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
        float3 F = FresnelSchlick(max(dot(N, V), 0.0), F0);
        ambient = (1.0 - F) * (1.0 - metallic) * diffuseEnv * albedo;
    }

    ambient *= uFrame.shadowTexelSize.w * matAo;
    float3 color = ambient + Lo + albedo * emissive;
    if (texErrorView) {
        color = (pbrArrayIdx >= 0) ? compressionErrHeat : float3(0.04, 0.05, 0.08);
    }

    float2 motion = float2(2.0, 2.0);
    if (i.inCurrClipUnjittered.w > 1e-4 && i.inPrevClipUnjittered.w > 1e-4) {
        float2 currNdc = i.inCurrClipUnjittered.xy / i.inCurrClipUnjittered.w;
        float2 prevNdc = i.inPrevClipUnjittered.xy / i.inPrevClipUnjittered.w;
        float2 currUv = currNdc * 0.5 + 0.5;
        float2 prevUv = prevNdc * 0.5 + 0.5;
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
