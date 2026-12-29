#include "common/scene_common.hlsli"

// Mobile Split-Sum Specular IBL + Box-Projected Parallax Reflection + Lagarde Specular Occlusion
MNR_BIND(0, 0) cbuffer IblApplyUBO {
    float4x4 invViewProj;
    float4   cameraPosAndIntensity; // xyz = cameraWorldPos, w = iblIntensity
    float4   renderSizeInvSize;     // xy = renderExtent, zw = 1 / renderExtent
    float4   probeBoxMin;           // xyz = boxMin, w = useBoxParallax (1.0 / 0.0)
    float4   probeBoxMax;           // xyz = boxMax, w = maxPrefilterMip (5.0)
    float4   probeCenterPad;        // xyz = probeCenter, w = reserved
    float4   flagsVec;              // x = neuralGiActive, y = giCouplingEnabled (Sponza), z = debugIsolateSpecular, w = reserved
};

MNR_BIND(1, 0) Texture2D<float4>   uDepth;
MNR_BIND(2, 0) Texture2D<float4>   uNormalRoughness;
MNR_BIND(3, 0) Texture2D<float4>   uAlbedo;
MNR_BIND(4, 0) Texture2D<float4>   uAoBuffer;
MNR_BIND(5, 0) Texture2D<float4>   uIndirectGi;
MNR_BIND(6, 0) TextureCube<float4> uPrefilteredEnv;
MNR_BIND(7, 0) Texture2D<float4>   uBrdfLut;
MNR_BIND(8, 0) [[vk::image_format("rgba16f")]] RWTexture2D<float4> uSceneColor;
MNR_BIND(9, 0) SamplerState        uLinearSampler;

float3 ParallaxCorrectDir(float3 worldPos, float3 R, float3 bMin, float3 bMax, float3 probePos) {
    float3 safeR = select(abs(R) < float3(1e-5, 1e-5, 1e-5), float3(1e-5, 1e-5, 1e-5), R);
    float3 invR = 1.0 / safeR;
    float3 tMax = (bMax - worldPos) * invR;
    float3 tMin = (bMin - worldPos) * invR;
    float3 tFar = max(tMax, tMin);
    float dist = min(min(tFar.x, tFar.y), tFar.z);
    float3 hitPos = worldPos + R * max(dist, 0.0);
    float3 toHit = hitPos - probePos;
    float lenSq = dot(toHit, toHit);
    return (lenSq > 1e-8) ? (toHit * rsqrt(lenSq)) : R;
}

float ComputeSpecularOcclusion(float NdotV, float ao, float roughness) {
    return clamp(pow(max(NdotV + ao, 1e-5), exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int2 px = int2(dispatchId.xy);
    int rw = int(renderSizeInvSize.x + 0.5);
    int rh = int(renderSizeInvSize.y + 0.5);
    if (px.x >= rw || px.y >= rh) return;

    bool debugOnly = flagsVec.z > 0.5;
    float depth = uDepth.Load(int3(px, 0)).r;
    if (depth <= 1e-5) {
        if (debugOnly) {
            uSceneColor[px] = float4(0.0, 0.0, 0.0, 0.0);
        }
        return;
    }

    float4 sceneRgba = uSceneColor[px];
    if (sceneRgba.a >= 0.5) {
        if (debugOnly) {
            uSceneColor[px] = float4(0.0, 0.0, 0.0, sceneRgba.a);
        }
        return;
    }

    float2 uv = (float2(px) + 0.5) * renderSizeInvSize.zw;
    float4 clipPos = float4(uv * 2.0 - 1.0, depth, 1.0);
    float4 worldH = mul(invViewProj, clipPos);
    float3 worldPos = worldH.xyz / max(abs(worldH.w), 1e-5) * sign(worldH.w);

    float4 nr = uNormalRoughness.Load(int3(px, 0));
    float nLen = length(nr.xyz);
    if (nLen < 1e-4) {
        if (debugOnly) uSceneColor[px] = float4(0.0, 0.0, 0.0, sceneRgba.a);
        return;
    }
    float3 N = nr.xyz / nLen;
    float roughness = clamp(nr.w, 0.04, 1.0);

    float4 albMet = uAlbedo.Load(int3(px, 0));
    float3 albedo = albMet.rgb;
    float metallic = clamp(albMet.a, 0.0, 1.0);
    float ao = clamp(uAoBuffer.Load(int3(px, 0)).r, 0.04, 1.0);

    float3 toCam = cameraPosAndIntensity.xyz - worldPos;
    float3 V = (dot(toCam, toCam) > 1e-8) ? normalize(toCam) : N;
    float NdotV = max(dot(N, V), 1e-3);
    float3 R = reflect(-V, N);

    float3 sampleDir = R;
    if (probeBoxMin.w > 0.5) {
        sampleDir = ParallaxCorrectDir(worldPos, R, probeBoxMin.xyz, probeBoxMax.xyz, probeCenterPad.xyz);
    }

    float horizon = clamp(1.0 + dot(R, N), 0.0, 1.0);
    horizon *= horizon;

    float lod = roughness * probeBoxMax.w;
    float3 prefilteredColor = uPrefilteredEnv.SampleLevel(uLinearSampler, sampleDir, lod).rgb;

    float3 F0 = lerp(float3(0.04, 0.04, 0.04), albedo, metallic);
    float2 envBrdf = uBrdfLut.SampleLevel(uLinearSampler, float2(NdotV, roughness), 0.0).rg;
    float3 FssEss = F0 * envBrdf.x + envBrdf.y;
    float Ess = envBrdf.x + envBrdf.y;
    float Ems = max(1.0 - Ess, 0.0);
    float3 Favg = F0 + (1.0 - F0) / 21.0;
    float3 Fms = FssEss * Favg / max(1.0 - Ems * Favg, float3(1e-4, 1e-4, 1e-4));
    float3 specBrdf = FssEss + Fms * Ems;

    float specAO = ComputeSpecularOcclusion(NdotV, ao, roughness);

    float giMod = 1.0;
    if (flagsVec.x > 0.5 && flagsVec.y > 0.5) {
        float3 giRaw = uIndirectGi.Load(int3(px, 0)).rgb / ao;
        float giLum = Luminance(giRaw);
        float roughCoupling = smoothstep(0.18, 0.75, roughness) * (1.0 - metallic * 0.65);
        float localScale = clamp(giLum * 1.45 + 0.18, 0.22, 1.15);
        giMod = lerp(1.0, localScale, roughCoupling);
    }

    float3 specIbl = prefilteredColor * specBrdf * (specAO * horizon * giMod * cameraPosAndIntensity.w);

    if (debugOnly) {
        uSceneColor[px] = float4(specIbl, sceneRgba.a);
    } else {
        uSceneColor[px] = float4(sceneRgba.rgb + specIbl, sceneRgba.a);
    }
}
