#version 450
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
    vec4 pbrParams;   // x=roughness, y=metallic, z=emissive, w=textureIndex
    vec4 extraParams; // x=pbrArrayIndex (-1 legacy), y=normalStrength, z=0, w=0
};

layout(set = 0, binding = 0) uniform FrameUBO {
    FrameUniforms uFrame;
};

// Strictly 9 + 1 shadow + 3 active PBR arrays + 3 ref PBR arrays = 16 fragment samplers (Vulkan 1.1 floor!)
layout(set = 0, binding = 1) uniform sampler2D uTextures[9];

layout(std430, set = 0, binding = 2) readonly buffer ObjectSSBO {
    ObjectData uObjects[];
};

layout(set = 0, binding = 3) uniform sampler2DShadow uShadowMap;
layout(set = 0, binding = 4) uniform sampler2DArray uPbrAlbedoArray;
layout(set = 0, binding = 5) uniform sampler2DArray uPbrNormalArray;
layout(set = 0, binding = 6) uniform sampler2DArray uPbrOrmArray;
layout(set = 0, binding = 7) uniform sampler2DArray uRefAlbedoArray;
layout(set = 0, binding = 8) uniform sampler2DArray uRefNormalArray;
layout(set = 0, binding = 9) uniform sampler2DArray uRefOrmArray;

layout(push_constant) uniform DrawPush {
    uint objectIndex;
    uint forceRef;
} uDraw;

// MRT outputs matching UE-style research G-Buffer
layout(location = 0) out vec4 outSceneColor;      // Linear HDR lit color
layout(location = 1) out vec4 outAlbedo;          // rgb = albedo, a = metallic
layout(location = 2) out vec4 outNormalRoughness; // xyz = world normal, w = roughness
layout(location = 3) out vec4 outMotionVector;    // xy = prevUV - currUV (unjittered), zw = Lightmap UV2 or (-1,-1)

const float PI = 3.14159265359;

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

// Mobile-friendly 5-tap hardware PCF shadow filter (D16_UNORM + normal-offset bias)
float SampleShadowPCF(vec3 worldPos, vec3 N, vec3 L) {
    if (uFrame.mipAndSceneParams.z < 0.5) return 1.0;

    float NdotL = max(dot(N, L), 0.0);
    // Normal-offset bias prevents shadow acne on grazing surfaces while keeping contacts tight
    vec3 biasedPos = worldPos + N * (uFrame.shadowTexelSize.z * (1.0 - NdotL * 0.65));
    vec4 lightClip = uFrame.lightViewProj * vec4(biasedPos, 1.0);
    vec3 proj = lightClip.xyz / max(lightClip.w, 1e-5);
    vec2 uv = proj.xy * 0.5 + 0.5;
    float depth = proj.z - uFrame.mipAndSceneParams.w;

    if (uv.x < 0.002 || uv.x > 0.998 || uv.y < 0.002 || uv.y > 0.998 || depth < 0.0 || depth > 1.0) {
        return 1.0;
    }

    vec2 texel = uFrame.shadowTexelSize.xy;
    // 5-tap rotated PCF (hardware bilinear compare on each tap -> effectively soft 4x4 kernel on mobile!)
    float sum = texture(uShadowMap, vec3(uv, depth)) * 0.4;
    sum += texture(uShadowMap, vec3(uv + vec2(-0.75, -0.75) * texel, depth)) * 0.15;
    sum += texture(uShadowMap, vec3(uv + vec2( 0.75, -0.75) * texel, depth)) * 0.15;
    sum += texture(uShadowMap, vec3(uv + vec2(-0.75,  0.75) * texel, depth)) * 0.15;
    sum += texture(uShadowMap, vec3(uv + vec2( 0.75,  0.75) * texel, depth)) * 0.15;
    return sum;
}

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

    if (pbrArrayIdx >= 0) {
        vec3 uvw = vec3(inUv, float(pbrArrayIdx));
        bool useRef = (uDraw.forceRef != 0u);

        vec3 activeAlb = vec3(1.0);
        vec3 activeNor = vec3(0.0, 0.0, 1.0);
        vec3 activeOrm = vec3(1.0, 0.5, 0.0);
        if (!useRef || texErrorView) {
            activeAlb = texture(uPbrAlbedoArray, uvw, mipBias).rgb;
            vec2 activeNorXy = texture(uPbrNormalArray, uvw, mipBias).xy * 2.0 - 1.0;
            activeNor = vec3(activeNorXy, sqrt(max(1.0 - dot(activeNorXy, activeNorXy), 0.0025)));
            activeOrm = texture(uPbrOrmArray, uvw, mipBias).rgb;
        }

        vec3 sampleAlb = activeAlb;
        vec3 sampleNor = activeNor;
        vec3 sampleOrm = activeOrm;

        if (useRef || texErrorView) {
            vec3 refAlb = texture(uRefAlbedoArray, uvw, mipBias).rgb;
            vec2 refNorXy = texture(uRefNormalArray, uvw, mipBias).xy * 2.0 - 1.0;
            vec3 refNor = vec3(refNorXy, sqrt(max(1.0 - dot(refNorXy, refNorXy), 0.0025)));
            vec3 refOrm = texture(uRefOrmArray, uvw, mipBias).rgb;
            if (useRef) {
                sampleAlb = refAlb;
                sampleNor = refNor;
                sampleOrm = refOrm;
            }
            if (texErrorView) {
                vec3 dAlb = abs(LinearToSrgb(max(activeAlb, vec3(0.0))) - LinearToSrgb(max(refAlb, vec3(0.0))));
                vec3 na = normalize(activeNor);
                vec3 nr = normalize(refNor);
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
    float t = uFrame.cameraPosTime.w;
    int lightingProfile = int(uFrame.mipAndSceneParams.y + 0.5);

    vec3 Lo = vec3(0.0);
    vec3 ambient = vec3(0.0);

    if (lightingProfile == 1) {
        // Cornell Box Indoor GI lighting profile: ceiling area light + directional key shadow
        vec3 areaPos = vec3(0.0, 4.95, -0.1);
        vec3 toArea = areaPos - inWorldPos;
        float distA = length(toArea);
        vec3 L = toArea / max(distA, 1e-3);
        float areaFacing = clamp(dot(vec3(0.0, -1.0, 0.0), -L), 0.15, 1.0);
        float shadow = mix(0.22, 1.0, SampleShadowPCF(inWorldPos, N, normalize(uFrame.sunDirIntensity.xyz)));
        Lo += EvalPbrLight(N, V, L, vec3(2.9, 2.75, 2.45) * areaFacing * (18.0 / (distA * distA + 1.5)), albedo, roughness, metallic) * shadow;

        // Moving warm GI probe orb light
        vec3 probePos = vec3(1.25 * cos(t * 0.75), 3.4 + 0.22 * sin(t * 1.5), 1.25 * sin(t * 0.75));
        vec3 toP = probePos - inWorldPos;
        float distP = length(toP);
        Lo += EvalPbrLight(N, V, toP / max(distP, 1e-3), vec3(1.1, 0.85, 0.55) * (4.5 / (distP * distP + 0.8)), albedo, roughness, metallic);

        ambient = vec3(0.06, 0.06, 0.065) * albedo;
    } else if (lightingProfile == 2) {
        // Sponza Atrium lighting profile: physical TOD sunlit nave + all 4 corridor lanterns
        vec3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
        vec3 sunRad = uFrame.sunColorAndHour.rgb;
        if (dot(sunRad, sunRad) > 1e-5) {
            float shadow = SampleShadowPCF(inWorldPos, N, sunDir);
            Lo += EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
        }

        // All 4 corridor pedestal lanterns (localized cozy pools so sunlight dominates day & lanterns shine at night!)
        vec3 lanterns[4] = {
            vec3(-4.0, 1.7, -2.4),
            vec3(-1.2, 1.7,  2.4),
            vec3( 1.6, 1.7, -2.4),
            vec3( 4.4, 1.7,  2.4)
        };
        for (int i = 0; i < 4; ++i) {
            vec3 toL = lanterns[i] - inWorldPos;
            float dL = length(toL);
            Lo += EvalPbrLight(N, V, toL / max(dL, 1e-3), vec3(1.35, 0.72, 0.28) * (2.6 / (dL * dL + 0.8)), albedo, roughness, metallic);
        }
        vec3 orbPos = vec3(2.6 * cos(t * 0.9), 1.75 + 0.22 * sin(t * 1.8), 2.6 * sin(t * 0.9));
        vec3 toO = orbPos - inWorldPos;
        float dO = length(toO);
        Lo += EvalPbrLight(N, V, toO / max(dO, 1e-3), vec3(0.35, 0.75, 1.35) * (2.8 / (dO * dO + 1.0)), albedo, roughness, metallic);

        float atriumMask = smoothstep(4.6, 2.4, abs(inWorldPos.z));
        vec3 skyCol = uFrame.skyColorAndFactor.rgb * 1.35 * mix(0.42, 1.0, atriumMask);
        vec3 groundCol = (vec3(0.06, 0.045, 0.035) + sunRad * 0.042);
        ambient = mix(groundCol, skyCol, N.y * 0.5 + 0.5) * albedo * (1.0 - metallic * 0.7);
    } else if (lightingProfile == 3) {
        // Static Calibrated 3-Point Look-Dev Studio Lighting (Texture Compression Lab — ZERO time-varying lights!)
        vec3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
        vec3 sunRad = uFrame.sunColorAndHour.rgb * uFrame.sunDirIntensity.w;
        if (dot(sunRad, sunRad) > 1e-5) {
            float shadow = SampleShadowPCF(inWorldPos, N, sunDir);
            Lo = EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
        }
        // Static warm key-fill (front-right) + static cool rim-fill (front-left)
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
    } else {
        // Default Studio / NSS / Material Gallery PBR lighting + directional shadow map (TOD-aware!)
        vec3 sunDir = normalize(uFrame.sunDirIntensity.xyz);
        vec3 sunRad = uFrame.sunColorAndHour.rgb * uFrame.sunDirIntensity.w;
        if (dot(sunRad, sunRad) > 1e-5) {
            float shadow = SampleShadowPCF(inWorldPos, N, sunDir);
            Lo = EvalPbrLight(N, V, sunDir, sunRad, albedo, roughness, metallic) * shadow;
        }

        vec3 pLight1 = vec3(3.2 * cos(t * 0.7), 3.4, 2.5 * sin(t * 0.7));
        vec3 toL1 = pLight1 - inWorldPos;
        float dist1 = length(toL1);
        Lo += EvalPbrLight(N, V, toL1 / max(dist1, 1e-3), vec3(1.4, 0.85, 0.55) * (12.0 / (dist1 * dist1 + 1.0)), albedo, roughness, metallic);

        vec3 pLight2 = vec3(-3.0, 2.8, 2.6);
        vec3 toL2 = pLight2 - inWorldPos;
        float dist2 = length(toL2);
        Lo += EvalPbrLight(N, V, toL2 / max(dist2, 1e-3), vec3(0.45, 0.75, 1.35) * (10.0 / (dist2 * dist2 + 1.0)), albedo, roughness, metallic);

        vec3 skyCol = uFrame.skyColorAndFactor.rgb;
        vec3 groundCol = vec3(0.05, 0.045, 0.045) + sunRad * 0.032;
        vec3 diffuseEnv = mix(groundCol, skyCol, N.y * 0.5 + 0.5);
        vec3 F0 = mix(vec3(0.04), albedo, metallic);
        vec3 F = FresnelSchlick(max(dot(N, V), 0.0), F0);
        // Specular environment reflection is handled physically by IblPass (Split-Sum Cubemap + BRDF LUT)
        ambient = (1.0 - F) * (1.0 - metallic) * diffuseEnv * albedo;
    }

    // Decouple direct vs indirect ambient so NeuralGiPass can inject true multi-bounce GI cleanly
    ambient *= uFrame.shadowTexelSize.w * matAo;
    vec3 color = ambient + Lo + albedo * emissive;
    if (texErrorView) {
        color = (pbrArrayIdx >= 0) ? compressionErrHeat : vec3(0.04, 0.05, 0.08);
    }

    // Exact unjittered screen-space motion vector (prevUV - currUV) with behind-camera w<=0 protection
    vec2 motion = vec2(2.0, 2.0); // Out-of-bounds sentinel rejects invalid history when vertex crosses near plane
    if (inCurrClipUnjittered.w > 1e-4 && inPrevClipUnjittered.w > 1e-4) {
        vec2 currNdc = inCurrClipUnjittered.xy / inCurrClipUnjittered.w;
        vec2 prevNdc = inPrevClipUnjittered.xy / inPrevClipUnjittered.w;
        vec2 currUv = currNdc * 0.5 + 0.5;
        vec2 prevUv = prevNdc * 0.5 + 0.5;
        motion = prevUv - currUv;
    }

    // Pack emissive mask in unused sceneColor.a (preserves strict 4-MRT mobile G-Buffer) so
    // Mobile GTAO skips glowing light sources (prevents fake dark AO rings beneath emitters).
    float emissiveMask = clamp(emissive * 0.5, 0.0, 1.0);
    outSceneColor = vec4(color, emissiveMask);
    outAlbedo = vec4(albedo, metallic);
    outNormalRoughness = vec4(N, roughness);
    outMotionVector = vec4(motion, inUv2);
}
