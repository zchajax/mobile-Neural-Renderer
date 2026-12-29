#include "common/rhi_compat.hlsli"

// Dynamic Scene-Aware & TOD-Aware Environment Reflection Probe Generator (128x128x6 RGBA16F)
MNR_BIND(0, 0) cbuffer IblGenUBO {
    float4 sunDirIntensity; // xyz = sunDir, w = lightingProfile (0=Studio, 1=Cornell, 2=Sponza)
    float4 sunColorAndHour; // xyz = sunRadiance, w = todHour
    float4 skyColorAndTod;  // xyz = skyRadiance, w = todEnabled
    float4 probeCenterPad;  // xyz = reflection capture world origin, w = cubemapSize
};

MNR_BIND(1, 0) [[vk::image_format("rgba16f")]] RWTexture2DArray<float4> uEnvCube;

float3 CubeDirFromTexel(int2 px, int face, float invSize) {
    float u = (float(px.x) + 0.5) * invSize * 2.0 - 1.0;
    float v = (float(px.y) + 0.5) * invSize * 2.0 - 1.0;
    if (face == 0) return normalize(float3( 1.0, -v, -u));
    if (face == 1) return normalize(float3(-1.0, -v,  u));
    if (face == 2) return normalize(float3(   u,  1.0,  v));
    if (face == 3) return normalize(float3(   u, -1.0, -v));
    if (face == 4) return normalize(float3(   u, -v,  1.0));
    return normalize(float3(-u, -v, -1.0));
}

float3 EvalTodSky(float3 dir, float3 sunDir, float3 sunRad, float3 skyRad) {
    float up = clamp(dir.y, 0.0, 1.0);
    float sunHeight = clamp(sunDir.y, 0.0, 1.0);
    float3 horizonCol = lerp(skyRad * 0.55 + float3(0.025, 0.028, 0.04),
                             skyRad * 1.45 + sunRad * 0.16,
                             smoothstep(0.0, 0.35, sunHeight + 0.15));
    float3 zenithCol = skyRad * 1.65 + float3(0.015, 0.025, 0.045);
    float3 sky = lerp(horizonCol, zenithCol, pow(max(up, 0.0), 0.52));

    float sunCos = max(dot(dir, sunDir), 0.0);
    float sunGlow = pow(sunCos, 16.0) * 0.30 + pow(sunCos, 140.0) * 1.8;
    float sunDisc = smoothstep(0.9970, 0.9994, sunCos) * 7.5;
    sky += sunRad * (sunGlow + sunDisc);
    return sky;
}

void IntersectInteriorBox(float3 orig, float3 dir, float3 bMin, float3 bMax, out float3 hitPos, out float3 hitNormal) {
    float3 safeDir = select(abs(dir) < float3(1e-5, 1e-5, 1e-5), float3(1e-5, 1e-5, 1e-5), dir);
    float3 invD = 1.0 / safeDir;
    float3 t0 = (bMin - orig) * invD;
    float3 t1 = (bMax - orig) * invD;
    float3 tFar = max(t0, t1);
    float t = min(min(tFar.x, tFar.y), tFar.z);
    hitPos = orig + dir * max(t, 0.0);

    float3 c = 0.5 * (bMin + bMax);
    float3 h = max(0.5 * (bMax - bMin), float3(1e-4, 1e-4, 1e-4));
    float3 rel = (hitPos - c) / h;
    float3 aRel = abs(rel);
    if (aRel.x >= aRel.y && aRel.x >= aRel.z) {
        hitNormal = float3(-sign(rel.x), 0.0, 0.0);
    } else if (aRel.y >= aRel.x && aRel.y >= aRel.z) {
        hitNormal = float3(0.0, -sign(rel.y), 0.0);
    } else {
        hitNormal = float3(0.0, 0.0, -sign(rel.z));
    }
}

float3 EvalStudioHdri(float3 dir, float3 sunDir, float3 sunRad, float3 skyRad) {
    float3 col;
    if (dir.y >= 0.0) {
        float3 sky = EvalTodSky(dir, sunDir, sunRad * 0.75, skyRad);
        float boxKey = smoothstep(0.55, 0.88, dir.y) * smoothstep(0.55, 0.25, abs(dir.x - 0.35)) * smoothstep(0.65, 0.35, abs(dir.z - 0.10));
        float boxRim = smoothstep(0.20, 0.55, dir.y) * smoothstep(0.45, 0.15, abs(dir.x + 0.65)) * smoothstep(0.55, 0.25, abs(dir.z + 0.25));
        float horizonBand = exp(-abs(dir.y - 0.06) * 14.0) * 0.38;
        col = sky * 0.72 + float3(3.4, 3.2, 2.95) * boxKey + float3(1.45, 1.85, 2.55) * boxRim + (skyRad + float3(0.28, 0.30, 0.34)) * horizonBand;
    } else {
        float down = clamp(-dir.y, 0.0, 1.0);
        float3 baseGround = float3(0.09, 0.095, 0.11) + sunRad * 0.035;
        float2 gUv = dir.xz / max(-dir.y, 0.12);
        float checker = step(0.0, sin(gUv.x * 3.14159) * sin(gUv.y * 3.14159));
        col = baseGround * lerp(0.72, 1.25, checker * smoothstep(0.02, 0.25, down));
    }
    return col;
}

float3 EvalCornellEnv(float3 dir, float3 probePos) {
    float3 bMin = float3(-2.75, 0.0, -2.75);
    float3 bMax = float3( 2.75, 5.0,  2.75);
    float3 hitP, hitN;
    IntersectInteriorBox(probePos, dir, bMin, bMax, hitP, hitN);

    if (hitN.y < -0.5 && abs(hitP.x) <= 0.78 && abs(hitP.z + 0.10) <= 0.78) {
        return float3(6.8, 6.4, 5.7);
    }

    float3 albedo = float3(0.82, 0.80, 0.78);
    if (hitN.x > 0.5) albedo = float3(0.84, 0.14, 0.12);
    else if (hitN.x < -0.5) albedo = float3(0.14, 0.72, 0.22);
    else if (hitN.z < -0.5) albedo = float3(0.20, 0.21, 0.24);

    float3 toLight = float3(0.0, 4.95, -0.1) - hitP;
    float dist = length(toLight);
    float3 L = toLight / max(dist, 1e-3);
    float ndotl = max(dot(hitN, L), 0.0);
    float facing = clamp(-L.y, 0.15, 1.0);
    float direct = ndotl * facing * (12.0 / (dist * dist + 1.5));

    float3 bleed = lerp(float3(0.26, 0.14, 0.12), float3(0.14, 0.24, 0.15), clamp(hitP.x / 2.75 * 0.5 + 0.5, 0.0, 1.0));
    return albedo * (float3(1.0, 0.96, 0.88) * direct + bleed);
}

float3 EvalSponzaEnv(float3 dir, float3 probePos, float3 sunDir, float3 sunRad, float3 skyRad) {
    float3 bMin = float3(-8.75, 0.0, -5.4);
    float3 bMax = float3( 8.75, 8.4,  5.4);
    float3 hitP, hitN;
    IntersectInteriorBox(probePos, dir, bMin, bMax, hitP, hitN);

    if (hitN.y < -0.5 && abs(hitP.z) < 3.05) {
        return EvalTodSky(dir, sunDir, sunRad, skyRad);
    }

    float3 albedo = float3(0.84, 0.78, 0.69);
    if (hitN.y > 0.5) {
        albedo = float3(0.76, 0.70, 0.60);
    } else if (abs(hitN.z) > 0.5 && hitP.y > 0.8 && hitP.y < 3.2) {
        float bay = frac((hitP.x + 6.0) / 2.6);
        if (bay > 0.22 && bay < 0.78) {
            int bayIdx = int(floor((hitP.x + 6.0) / 2.6));
            int mod3 = ((bayIdx % 3) + 3) % 3;
            if (mod3 == 0) albedo = float3(0.80, 0.22, 0.18);
            else if (mod3 == 1) albedo = float3(0.20, 0.54, 0.32);
            else albedo = float3(0.20, 0.36, 0.74);
        }
    }

    float ndotl = max(dot(hitN, sunDir), 0.0);
    float atriumVis = smoothstep(4.6, 2.2, abs(hitP.z)) * smoothstep(0.0, 2.0, hitP.y + 1.2);
    float3 rad = albedo * (sunRad * ndotl * atriumVis * 0.65 + skyRad * (0.45 + 0.35 * max(hitN.y, 0.0)));

    const float3 lanterns[4] = {
        float3(-4.0, 1.7, -2.4),
        float3(-1.2, 1.7,  2.4),
        float3( 1.6, 1.7, -2.4),
        float3( 4.4, 1.7,  2.4)
    };
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float3 toL = lanterns[i] - hitP;
        float d2 = dot(toL, toL);
        rad += albedo * float3(1.5, 0.78, 0.30) * (2.2 / (d2 + 1.2));

        float3 lDir = normalize(lanterns[i] - probePos);
        float bulb = smoothstep(0.985, 0.997, dot(dir, lDir));
        rad += float3(4.5, 2.8, 1.1) * bulb;
    }
    return rad;
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchId : SV_DispatchThreadID) {
    int sz = int(probeCenterPad.w + 0.5);
    int2 px = int2(dispatchId.xy);
    int face = int(dispatchId.z);
    if (px.x >= sz || px.y >= sz || face >= 6) return;

    float3 dir = CubeDirFromTexel(px, face, 1.0 / float(sz));
    int profile = int(sunDirIntensity.w + 0.5);
    float3 sunDir = normalize(sunDirIntensity.xyz);
    float3 sunRad = sunColorAndHour.rgb;
    float3 skyRad = skyColorAndTod.rgb;

    float3 col;
    if (profile == 1) {
        col = EvalCornellEnv(dir, probeCenterPad.xyz);
    } else if (profile == 2) {
        col = EvalSponzaEnv(dir, probeCenterPad.xyz, sunDir, sunRad, skyRad);
    } else {
        col = EvalStudioHdri(dir, sunDir, sunRad, skyRad);
    }

    col = clamp(col, float3(0.0, 0.0, 0.0), float3(12.0, 12.0, 12.0));
    uEnvCube[int3(px, face)] = float4(col, 1.0);
}
