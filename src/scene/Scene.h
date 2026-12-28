#pragma once

#include "scene/Mesh.h"
#include "scene/LightmapAtlas.h"
#include "neural/NtcDecoder.h"
#include "rhi/VulkanContext.h"

#include <string>
#include <vector>

namespace mnr {

class Scene {
public:
    // 9 legacy albedo + 1 shadow + 3 active PBR arrays + 3 reference PBR arrays = 16 fragment samplers (Vulkan 1.1 floor!)
    static constexpr uint32_t kMaxTextures = 9;
    static constexpr uint32_t kPbrLabMaterialCount = 12;

    struct PbrCompressionMetrics {
        float albedoPsnrDb = 0.0f;
        float normalPsnrDb = 0.0f;
        float normalAngErrDeg = 0.0f;
        float ormPsnrDb = 0.0f;
        float bppWithMips = 0.0f;
        uint32_t compressedBytes = 0;
    };

    struct PbrMaterialMeta {
        std::string slot;
        std::string displayName;
        std::string category;
        std::string provider;
        std::string assetId;
        PbrCompressionMetrics astc4x4;
        PbrCompressionMetrics astc6x6;
        PbrCompressionMetrics astc8x8;
        PbrCompressionMetrics ntc;
        float ntcMip1AlbedoPsnrDb = 0.0f;
        float ntcMip1NormalAngErrDeg = 0.0f;
    };

    struct PbrTextureArraySet {
        GpuImage albedoArray;
        GpuImage normalArray;
        GpuImage ormArray;
        uint32_t layerCount = 0;
        uint32_t resolution = 0;
        size_t diskBytes = 0;
        size_t vramBytes = 0;
        float loadTimeMs = 0.0f;
        bool nativeHardwareCompressed = false;
        bool valid = false;
    };

    // Builds one of the 5 built-in graphics/neural benchmark scenes
    void LoadPreset(VulkanContext& ctx, ScenePreset preset);
    void BuildShowcaseScene(VulkanContext& ctx) { LoadPreset(ctx, ScenePreset::SubPixelStress_NSS); }

    // Loads a custom glTF 2.0 (.gltf / .glb) scene (falls back to SubPixelStress on error)
    bool LoadGltf(VulkanContext& ctx, const std::string& gltfPath);

    // Switches active multi-channel PBR texture compression mode in TextureCompressionLab
    bool SwitchPbrCompressionMode(VulkanContext& ctx,
                                  TextureCompressionMode mode,
                                  const NeuralRuntimeManager* runtimeMgr = nullptr,
                                  NeuralJobScheduler* scheduler = nullptr,
                                  int ntcBackendPref = 0,
                                  int ntcTargetMip = 0,
                                  bool allowFp16Compute = true,
                                  bool forceNtcRedecode = false,
                                  bool ntcInlineFast32 = false);

    // Reloads .mntc / shared NTC decoder weights from disk (used by Hot-Reload button)
    bool ReloadNtcAssets(VulkanContext& ctx,
                         const NeuralRuntimeManager* runtimeMgr,
                         NeuralJobScheduler* scheduler,
                         int ntcBackendPref,
                         int ntcTargetMip,
                         bool allowFp16Compute,
                         bool ntcInlineFast32 = false);

    void Update(float dt, bool animate);
    void SetDeterministicTime(float timeSec);
    void Destroy(VulkanContext& ctx);

    const std::vector<GpuMesh>& GetMeshes() const { return mMeshes; }
    const std::vector<SceneObject>& GetObjects() const { return mObjects; }
    const std::vector<GpuImage>& GetTextures() const { return mTextures; }
    const PbrTextureArraySet& GetActivePbrArraySet() const;
    const PbrTextureArraySet& GetReferencePbrArraySet() const;
    const std::vector<PbrMaterialMeta>& GetPbrLabMaterials() const { return mPbrLabMaterials; }
    TextureCompressionMode GetActiveTexCompressionMode() const { return mActiveTexMode; }
    const NtcDecoder& GetNtcDecoder() const { return mNtcDecoder; }
    const NtcDecodeStats& GetNtcDecodeStats() const { return mNtcDecoder.GetStats(); }
    bool HasPbrLabMaterials() const { return !mPbrLabMaterials.empty(); }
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
    void CreateDummyPbrArraySet(VulkanContext& ctx);
    void DestroyPbrArraySet(VulkanContext& ctx, PbrTextureArraySet& set);
    bool EnsurePbrModeLoaded(VulkanContext& ctx, TextureCompressionMode mode);
    void LoadPbrLabManifest();
    void BuildSubPixelStressScene(VulkanContext& ctx);
    void BuildCornellBoxScene(VulkanContext& ctx);
    void BuildSponzaAtriumScene(VulkanContext& ctx);
    void BuildMaterialGalleryScene(VulkanContext& ctx);
    void BuildTextureCompressionLabScene(VulkanContext& ctx);

    uint32_t UploadMesh(VulkanContext& ctx, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices);
    void UpdateTransforms(bool savePrev);

    std::string mSceneName = "SubPixelStress_NSS";
    ScenePreset mPreset = ScenePreset::SubPixelStress_NSS;
    float mLightingProfile = 0.0f;
    std::vector<GpuMesh> mMeshes;
    std::vector<SceneObject> mObjects;
    std::vector<GpuImage> mTextures;
    PbrTextureArraySet mDummyPbrSet;
    PbrTextureArraySet mPbrModeSets[4]; // 0=Uncompressed, 1=Astc4x4, 2=Astc6x6, 3=Astc8x8 (owned by Scene)
    PbrTextureArraySet mNtcViewSet;     // Non-owning view into mNtcDecoder's physical 2D_ARRAY cache
    NtcDecoder mNtcDecoder;             // Single owner of unified .mntc NPU/GPU tile cache
    int mLastNtcBackendPref = -1;
    int mLastNtcTargetMip = -1;
    bool mLastNtcAllowFp16 = true;
    bool mLastNtcInlineFast32 = false;
    TextureCompressionMode mLastNtcDecodedMode = TextureCompressionMode::Uncompressed;
    TextureCompressionMode mActiveTexMode = TextureCompressionMode::Uncompressed;
    std::vector<PbrMaterialMeta> mPbrLabMaterials;
    std::vector<GiPrimitiveLayout> mGiPrimitives;
    uint32_t mLightmapAtlasRes = 0;
    float mElapsedTime = 0.0f;

    glm::vec3 mCameraTarget{0.0f, 1.4f, 0.0f};
    float mCameraDistance = 7.4f;
    float mCameraYawDeg = 18.0f;
    float mCameraPitchDeg = 15.0f;
};

} // namespace mnr
