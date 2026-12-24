#pragma once

#include "scene/Mesh.h"
#include "rhi/VulkanContext.h"

#include <string>
#include <vector>

namespace mnr {

class Scene {
public:
    static constexpr uint32_t kMaxTextures = 16;

    // Builds the built-in PBR + Neural Rendering stress-test showcase scene
    void BuildShowcaseScene(VulkanContext& ctx);

    // Loads a glTF 2.0 (.gltf / .glb) scene (falls back to Showcase on error)
    bool LoadGltf(VulkanContext& ctx, const std::string& gltfPath);

    void Update(float dt, bool animate);
    void SetDeterministicTime(float timeSec);
    void Destroy(VulkanContext& ctx);

    const std::vector<GpuMesh>& GetMeshes() const { return mMeshes; }
    const std::vector<SceneObject>& GetObjects() const { return mObjects; }
    const std::vector<GpuImage>& GetTextures() const { return mTextures; }
    const std::string& GetName() const { return mSceneName; }
    float GetElapsedTime() const { return mElapsedTime; }

    glm::vec3 GetSuggestedCameraTarget() const { return mCameraTarget; }
    float GetSuggestedCameraDistance() const { return mCameraDistance; }

private:
    void CreateDefaultTextures(VulkanContext& ctx);
    uint32_t UploadMesh(VulkanContext& ctx, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices);
    void UpdateTransforms(bool savePrev);

    std::string mSceneName = "NeuralShowcase";
    std::vector<GpuMesh> mMeshes;
    std::vector<SceneObject> mObjects;
    std::vector<GpuImage> mTextures;
    float mElapsedTime = 0.0f;

    glm::vec3 mCameraTarget{0.0f, 1.3f, 0.0f};
    float mCameraDistance = 7.2f;
};

} // namespace mnr
