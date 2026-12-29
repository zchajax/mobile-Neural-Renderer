#pragma once

#include "scene/Mesh.h"
#include "scene/DynamicGiLab.h"
#include "scene/LightmapAtlas.h"
#include "neural/NtcDecoder.h"
#include "rhi/Rhi.h"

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
        PbrCompressionMetrics astc10x10;
        PbrCompressionMetrics ntc;              // Alias of ntcTier64[Medium][0]
        PbrCompressionMetrics ntc64[3];         // Medium tier Mip0 / Mip1 / Mip2 (legacy alias)
        PbrCompressionMetrics ntcFast32[3];     // Medium tier Fast32 Mip0 / Mip1 / Mip2 (legacy alias)
        PbrCompressionMetrics ntcTier64[3][3];  // [0=Medium, 1=High, 2=Low][mip 0..2]
        PbrCompressionMetrics ntcTierFast32[3][3];
        bool hasAstc10x10 = false;
        bool hasNtc64Mip[3]{false, false, false};
        bool hasNtcFast32Mip[3]{false, false, false};
        bool hasNtcTier64[3][3]{};
        bool hasNtcTierFast32[3][3]{};
        float ntcMip1AlbedoPsnrDb = 0.0f;
        float ntcMip1NormalAngErrDeg = 0.0f;
    };

    struct TexLabMemoryBreakdown {
        size_t distributionDiskBytes = 0;       // Distribution payload for active mode
        size_t activeLatentWeightsBytes = 0;    // Resident .mntc + MLP weights + meta SSBOs (0 after budget-mode transcode!)
        size_t decodedCacheVramBytes = 0;       // Resident active texture array cache (0 for Inline)
        size_t residentNpuSlotsBytes = 0;       // Resident NPU/DirectML tile staging/AHB slots (0 when NPU released!)
        size_t transientPeakVramBytes = 0;      // Transient peak during decode/transcode (scratch + block staging)
        size_t referenceRawVramBytes = 0;       // Resident 192 MiB Raw A/B reference (0 in Production Budget Mode!)
        size_t otherCachedModesVramBytes = 0;   // Any additional cached mode arrays
        size_t totalResidentTexLabVramBytes = 0;// Exact sum of resident TexLab GPU resources
        bool rawReferenceResident = false;
        bool budgetModeActive = false;
        uint32_t loadedMaterialCount = 0;
        uint32_t expectedMaterialCount = 0;
    };

    struct PbrTextureArraySet {
        rhi::TextureHandle albedoArray;
        rhi::TextureHandle normalArray;
        rhi::TextureHandle ormArray;
        uint32_t layerCount = 0;
        uint32_t loadedFileCount = 0;
        uint32_t resolution = 0;
        size_t diskBytes = 0;
        size_t vramBytes = 0;
        float loadTimeMs = 0.0f;
        bool nativeHardwareCompressed = false;
        bool valid = false;
    };

    // Builds one of the built-in graphics/neural benchmark scenes
    void LoadPreset(rhi::IRhiDevice& device, ScenePreset preset,
                    bool texBudgetMode = false,
                    TextureCompressionMode initialTexMode = TextureCompressionMode::Uncompressed,
                    bool needTexCompareRef = false);
    void BuildShowcaseScene(rhi::IRhiDevice& device) { LoadPreset(device, ScenePreset::SubPixelStress_NSS); }

    // Loads a custom glTF 2.0 (.gltf / .glb) scene (falls back to SubPixelStress on error)
    bool LoadGltf(rhi::IRhiDevice& device, const std::string& gltfPath);

    // Loads a module-registered custom procedural scene by factory name via SceneFactoryRegistry
    bool LoadCustomFactory(rhi::IRhiDevice& device, const std::string& factoryName);
    uint32_t AddMesh(rhi::IRhiDevice& device, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices) {
        return UploadMesh(device, verts, indices);
    }
    void AddObject(const SceneObject& obj) { mObjects.push_back(obj); }
    void BeginCustomScene(rhi::IRhiDevice& device, const std::string& name, float lightingProfile = 0.0f);
    void FinalizeCustomScene(glm::vec3 camTarget, float camDist, float camYawDeg, float camPitchDeg);

    // Switches active multi-channel PBR texture compression mode in TextureCompressionLab
    bool SwitchPbrCompressionMode(rhi::IRhiDevice& device,
                                  TextureCompressionMode mode,
                                  const NeuralRuntimeManager* runtimeMgr = nullptr,
                                  NeuralJobScheduler* scheduler = nullptr,
                                  int ntcBackendPref = 0,
                                  int ntcTargetMip = 0,
                                  bool allowFp16Compute = true,
                                  bool forceNtcRedecode = false,
                                  bool ntcInlineFast32 = false,
                                  bool budgetMode = false,
                                  bool keepRawReference = true,
                                  NtcBitrateTier ntcTier = NtcBitrateTier::Medium);

    // Lazy-load or release the 192 MiB Raw A/B reference array (returns true if descriptor rebind needed)
    bool EnsureReferencePbrLoaded(rhi::IRhiDevice& device);
    bool ReleaseReferencePbrIfUnused(rhi::IRhiDevice& device);
    bool IsReferencePbrResident() const { return mPbrModeSets[0].valid; }
    TexLabMemoryBreakdown GetTexLabMemoryBreakdown() const;

    // Reloads .mntc / shared NTC decoder weights from disk (used by Hot-Reload button)
    bool ReloadNtcAssets(rhi::IRhiDevice& device,
                         const NeuralRuntimeManager* runtimeMgr,
                         NeuralJobScheduler* scheduler,
                         int ntcBackendPref,
                         int ntcTargetMip,
                         bool allowFp16Compute,
                         bool ntcInlineFast32 = false,
                         bool budgetMode = false,
                         bool keepRawReference = true,
                         NtcBitrateTier ntcTier = NtcBitrateTier::Medium);

    void Update(float dt, bool animate);
    void SetDeterministicTime(float timeSec);
    void ApplyDynamicGiLabState(const LabState& now);
    void Destroy(rhi::IRhiDevice& device);

    const std::vector<GpuMesh>& GetMeshes() const { return mMeshes; }
    const std::vector<SceneObject>& GetObjects() const { return mObjects; }
    const std::vector<rhi::TextureHandle>& GetTextures() const { return mTextures; }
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
    void CreateDefaultTextures(rhi::IRhiDevice& device);
    void CreateDummyPbrArraySet(rhi::IRhiDevice& device);
    void DestroyPbrArraySet(rhi::IRhiDevice& device, PbrTextureArraySet& set);
    bool EnsurePbrModeLoaded(rhi::IRhiDevice& device, TextureCompressionMode mode);
    void LoadPbrLabManifest();
    void BuildSubPixelStressScene(rhi::IRhiDevice& device);
    void BuildCornellBoxScene(rhi::IRhiDevice& device);
    void BuildSponzaAtriumScene(rhi::IRhiDevice& device);
    void BuildMaterialGalleryScene(rhi::IRhiDevice& device);
    void BuildTextureCompressionLabScene(rhi::IRhiDevice& device, bool texBudgetMode, bool preloadRawReference);
    void BuildDynamicGiLabScene(rhi::IRhiDevice& device);
    void LogTexLabExecutionTrace() const;

    uint32_t UploadMesh(rhi::IRhiDevice& device, const std::vector<Vertex>& verts, const std::vector<uint32_t>& indices);
    void UpdateTransforms(bool savePrev);

    std::string mSceneName = "SubPixelStress_NSS";
    ScenePreset mPreset = ScenePreset::SubPixelStress_NSS;
    float mLightingProfile = 0.0f;
    std::vector<GpuMesh> mMeshes;
    std::vector<SceneObject> mObjects;
    std::vector<rhi::TextureHandle> mTextures;
    PbrTextureArraySet mDummyPbrSet;
    PbrTextureArraySet mPbrModeSets[4]; // 0=Uncompressed, 1=Astc4x4, 2=Astc6x6, 3=Astc8x8 (owned by Scene)
    PbrTextureArraySet mNtcViewSet;     // Non-owning view into mNtcDecoder's physical 2D_ARRAY cache
    NtcDecoder mNtcDecoder;             // Single owner of unified .mntc NPU/GPU tile cache
    int mLastNtcBackendPref = -1;
    int mLastNtcTargetMip = -1;
    NtcBitrateTier mLastNtcBitrateTier = NtcBitrateTier::Medium;
    bool mLastNtcAllowFp16 = true;
    bool mLastNtcInlineFast32 = false;
    bool mTexBudgetMode = false;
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
