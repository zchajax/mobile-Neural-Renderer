#pragma once

#include "scene/Mesh.h"
#include "scene/LightmapAtlas.h"
#include "rhi/VulkanContext.h"

#include <string>
#include <vector>

namespace mnr {

class Scene {
public:
    // 15 albedo textures + 1 shadow map = 16 fragment samplers (strict Vulkan 1.1 mobile / MoltenVK limit!)
    static constexpr uint32_t kMaxTextures = 15;

    // Builds one of the 4 built-in classic graphics benchmark scenes
    void LoadPreset(VulkanContext& ctx, ScenePreset preset);
    void BuildShowcaseScene(VulkanContext& ctx) { LoadPreset(ctx, ScenePreset::SubPixelStress_NSS); }

    // Loads a custom glTF 2.0 (.gltf / .glb) scene (falls back to SubPixelStress on error)
    bool LoadGltf(VulkanContext& ctx, const std::string& gltfPath);

    void Update(float dt, bool animate);
    void SetDeterministicTime(float timeSec);
    void Destroy(VulkanContext& ctx);

    const std::vector<GpuMesh>& GetMeshes() const { return mMeshes; }
    const std::vector<SceneObject>& GetObjects() const { return mObjects; }
    const std::vector<GpuImage>& GetTextures() const { return mTextures; }
    const std::string& GetName() const { return mSceneName; }
    ScenePreset GetPreset() const { return mPreset; }
    // Lighting profile hint passed to PBR shader: 0=Studio/Outdoor, 1=CornellBox Indoor GI, 2=Sponza Atrium
    float GetLightingProfile() const { return mLightingProfile; }
    float GetElapsedTime() const { return mElapsedTime; }

    // Export exact static geometry + UV2 Lightmap Atlas layout JSON for 1:1 Python Neural GI training
    bool ExportGiLayoutJson(const std::string& jsonPath) const;
    uint32_t GetLightmapAtlasRes() const { return mLightmapAtlasRes; }

    glm::vec3 GetSuggestedCameraTarget() const { return mCameraTarget; }
    float GetSuggestedCameraDistance() const { return mCameraDistance; }
    float GetSuggestedCameraYaw() const { return mCameraYawDeg; }
    float GetSuggestedCameraPitch() const { return mCameraPitchDeg; }

private:
    void CreateDefaultTextures(VulkanContext& ctx);
    void BuildSubPixelStressScene(VulkanContext& ctx);
    void BuildCornellBoxScene(VulkanContext& ctx);
    void BuildSponzaAtriumScene(VulkanContext& ctx);
    void BuildMaterialGalleryScene(VulkanContext& ctx);

    uint32_t UploadMesh(VulkanContext& ctx, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices);
    void UpdateTransforms(bool savePrev);

    std::string mSceneName = "SubPixelStress_NSS";
    ScenePreset mPreset = ScenePreset::SubPixelStress_NSS;
    float mLightingProfile = 0.0f;
    std::vector<GpuMesh> mMeshes;
    std::vector<SceneObject> mObjects;
    std::vector<GpuImage> mTextures;
    std::vector<GiPrimitiveLayout> mGiPrimitives;
    uint32_t mLightmapAtlasRes = 0;
    float mElapsedTime = 0.0f;

    glm::vec3 mCameraTarget{0.0f, 1.4f, 0.0f};
    float mCameraDistance = 7.4f;
    float mCameraYawDeg = 18.0f;
    float mCameraPitchDeg = 15.0f;
};

} // namespace mnr
