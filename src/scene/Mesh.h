#pragma once

#include "core/Types.h"
#include "rhi/RhiTypes.h"

#include <cstddef>
#include <string>
#include <vector>

namespace mnr {

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec4 color{1.0f};
    glm::vec2 uv2{-1.0f, -1.0f};               // Non-overlapping Lightmap UV2 in [0,1]^2; (-1,-1) = dynamic/3D probe fallback
    glm::vec4 tangent{1.0f, 0.0f, 0.0f, 1.0f}; // xyz = object tangent, w = bitangent sign (+1 / -1)

    static rhi::VertexBindingDesc GetBindingDesc() {
        return {0, static_cast<uint32_t>(sizeof(Vertex))};
    }

    static std::vector<rhi::VertexAttributeDesc> GetAttributeDescs() {
        return {
            {0, 0, rhi::Format::R32G32B32_Float,    static_cast<uint32_t>(offsetof(Vertex, pos))},
            {1, 0, rhi::Format::R32G32B32_Float,    static_cast<uint32_t>(offsetof(Vertex, normal))},
            {2, 0, rhi::Format::R32G32_Float,       static_cast<uint32_t>(offsetof(Vertex, uv))},
            {3, 0, rhi::Format::R32G32B32A32_Float, static_cast<uint32_t>(offsetof(Vertex, color))},
            {4, 0, rhi::Format::R32G32_Float,       static_cast<uint32_t>(offsetof(Vertex, uv2))},
            {5, 0, rhi::Format::R32G32B32A32_Float, static_cast<uint32_t>(offsetof(Vertex, tangent))},
        };
    }
};

struct GpuMesh {
    rhi::BufferHandle vertexBuffer;
    rhi::BufferHandle indexBuffer;
    uint32_t indexCount = 0;
};

struct PbrMaterial {
    glm::vec4 baseColor{1.0f, 1.0f, 1.0f, 1.0f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float emissive = 0.0f;
    uint32_t textureIndex = 0;   // Legacy albedo slot in uTextures[0..kMaxTextures-1]
    int32_t pbrArrayIndex = -1;  // >= 0: multi-channel PBR material layer in uPbr{Albedo,Normal,Orm}Array
    float normalStrength = 1.0f; // Tangent-space normal map scale
};

struct SceneObject {
    uint32_t meshIndex = 0;
    uint32_t stableId = 0; // Stable semantic object ID (0 = background/unassigned; 10..25 in DynamicGI_Lab)
    PbrMaterial material;
    glm::mat4 model{1.0f};
    glm::mat4 prevModel{1.0f};

    // Optional static orientation & animation parameters (generates non-camera Motion Vectors for temporal neural tests)
    bool animated = false;
    glm::vec3 basePos{0.0f};
    glm::vec3 rotationEulerDeg{0.0f};
    glm::vec3 scale{1.0f};
    float orbitRadius = 0.0f;
    float orbitSpeed = 0.0f;
    float orbitPhase = 0.0f;
    float spinSpeed = 0.0f;
};

} // namespace mnr
