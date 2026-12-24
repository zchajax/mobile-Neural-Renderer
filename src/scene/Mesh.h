#pragma once

#include "core/Types.h"
#include "rhi/VulkanResources.h"

#include <string>
#include <vector>

namespace mnr {

struct Vertex {
    glm::vec3 pos;
    glm::vec3 normal;
    glm::vec2 uv;
    glm::vec4 color{1.0f};
    glm::vec2 uv2{-1.0f, -1.0f}; // Non-overlapping Lightmap UV2 in [0,1]^2; (-1,-1) = dynamic/3D probe fallback

    static VkVertexInputBindingDescription GetBindingDesc() {
        VkVertexInputBindingDescription b{};
        b.binding = 0;
        b.stride = sizeof(Vertex);
        b.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
        return b;
    }

    static std::vector<VkVertexInputAttributeDescription> GetAttributeDescs() {
        return {
            {0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos)},
            {1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
            {2, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
            {3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Vertex, color)},
            {4, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv2)},
        };
    }
};

struct GpuMesh {
    GpuBuffer vertexBuffer;
    GpuBuffer indexBuffer;
    uint32_t indexCount = 0;
};

struct PbrMaterial {
    glm::vec4 baseColor{1.0f, 1.0f, 1.0f, 1.0f};
    float roughness = 0.5f;
    float metallic = 0.0f;
    float emissive = 0.0f;
    uint32_t textureIndex = 0; // 0 = white, 1 = procedural checker, >=2 = loaded glTF textures
};

struct SceneObject {
    uint32_t meshIndex = 0;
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
