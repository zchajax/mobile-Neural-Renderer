#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

enum class LabLightType : uint32_t {
    Point = 0,
    Spot  = 1
};

enum class LabSolverMode : int {
    None  = 0,
    B3    = 1,
    N3Gnn = 2
};

enum class LabInspectMode : int {
    LitFinal      = 0, // rho * (D + G)
    DirectD       = 1, // D (linear irradiance / pi before receiver albedo)
    IndirectG     = 2, // G (solver indirect irradiance / pi; 0 when solver=none)
    ObjectId      = 3, // False-color visualization of raster objectId
    WorldNormal   = 4,
    Depth         = 5,
    Albedo        = 6,
    SplitDirectGi = 7, // A/B wipe: Left = Direct Only (rho*D), Right = Direct + Dynamic GI
    IndirectDir   = 8  // L1-SH dominant indirect light direction field (zero in sealed rooms)
};

struct LabAnchor {
    glm::dvec3 position{0.0};
    glm::dvec3 normal{0.0};
    uint32_t surfaceObjectId = 0;
    double area = 0.0; // Exposed surface area represented by this anchor, in m^2.
};

struct LabObject {
    uint32_t stableId = 0; // 0 reserved for background; 10..25 for room_v1 + props
    std::string name;
    std::string role;      // floor, ceiling, wall, door, partition, panel, box, actor_torso, actor_head
    glm::dvec3 center{0.0};
    glm::dvec3 fullSize{1.0};
    double yawDeg = 0.0;
    glm::dvec3 linearAlbedo{0.5};
    bool enabled = true;

    glm::mat4 model{1.0f};
    glm::mat4 prevModel{1.0f};
};

struct LabLight {
    std::string stableId;  // "L0", "L1", "L2"
    LabLightType type = LabLightType::Point;
    glm::dvec3 position{0.0};
    glm::dvec3 axis{0.0, -1.0, 0.0}; // Unit vector along spotlight direction
    glm::dvec3 intensityRgb{0.0};
    double softeningSq = 0.04;
    double innerAngleDeg = 15.0;
    double outerAngleDeg = 25.0;
    double innerCos = 0.9659258262890683;
    double outerCos = 0.9063077870366499;
    bool enabled = false;
};

struct LabCameraSpec {
    std::string id = "C0";
    glm::dvec3 eye{6.0, 1.8, 0.0};
    glm::dvec3 target{1.0, 0.75, 0.0};
    glm::dvec3 up{0.0, 1.0, 0.0};
    double fovYDeg = 50.0;
    double nearPlane = 0.1;
    double farPlane = 200.0;
};

struct LabProbeSpec {
    std::string name;
    glm::dvec3 position{0.0};
    glm::dvec3 normal{0.0, 1.0, 0.0};
    uint32_t surfaceObjectId = 10;
    bool attachedToObject = false;
    glm::dvec3 localPos{0.0};
    glm::dvec3 localNormal{0.0, 1.0, 0.0};
};

struct LabDefinition {
    std::string layoutVersion = "room_v1";
    uint32_t worldSeed = 0;
    std::vector<LabObject> roomObjects;   // IDs 10..20 (11 boxes)
    LabObject partitionWall;              // ID 21 (maze)
    LabObject rotatingPanel;              // ID 22 (panel / mix)
    LabObject slidingBox;                 // ID 23 (box)
    LabObject actorTorso;                 // ID 24 (actor-* / mix)
    LabObject actorHead;                  // ID 25 (actor-* / mix)
    std::vector<LabProbeSpec> baseProbes; // P-, P+, P0, Ps, Po, Pd, Pr, Pg, Pa, Pc
};

struct LabControls {
    std::string caseName = "door";
    uint32_t worldSeed = 0;
    bool playing = true;
    bool manualOverride = false;
    bool lockCamera = true;
    bool forceColdHistory = false;
    bool calibrateMode = true;
    LabSolverMode solver = LabSolverMode::None;
    LabInspectMode inspectMode = LabInspectMode::LitFinal;
    uint32_t giAnchorCount = 192; // Dynamic live anchor budget [16..256] (snapshot mode uses snapshot's anchors)
    bool giDetailTimings = false;
    bool glossyIndirect = false;  // Real-time SG glossy specular from Neural L1-SH (off in calibrated PT captures)
    float glossyRoughness = 0.25f;

    uint32_t logicalFrame = 0;
    static constexpr uint32_t kSequenceLength = 210; // f = 0..209 @ 60 logical fps (3.5s)

    // Manual override values (used only when manualOverride == true)
    float manualDoorOpen = 0.5f;
    bool manualPartition = false;
    bool manualLight0Enabled = true;
    glm::vec3 manualLight0Pos{-1.6f, 1.6f, 0.0f};
    glm::vec3 manualLight0Rgb{24.0f, 24.0f, 24.0f};
    float manualLight0Scale = 1.0f;
    bool manualLight1Enabled = false;
    glm::vec3 manualLight1Pos{2.0f, 1.5f, 0.0f};
    glm::vec3 manualLight1Rgb{16.0f, 16.0f, 16.0f};
    float manualLight1Scale = 1.0f;

    // One-shot interactive triggers
    int requestStepDelta = 0;
    bool requestReset = false;
    bool requestCaptureFrame = false;
    bool hasCustomCamOverride = false;
};

struct LabState {
    std::string layoutVersion = "room_v1";
    std::string caseName = "door";
    uint32_t worldSeed = 0;
    uint32_t logicalFrame = 0;
    uint32_t previousLogicalFrame = 0;
    double timeSec = 0.0;
    bool historyReset = true;
    double doorOpen = 0.0;

    std::vector<LabObject> objects; // Enabled objects only, deterministic order
    std::vector<LabLight> lights;   // Enabled lights only
    LabCameraSpec camera;
    std::vector<LabProbeSpec> probes;

    uint64_t worldKey = 0;          // Geometry + material + active lights (excludes frame & camera)
    uint64_t physicalStateVersion = 0;
    LabSolverMode solver = LabSolverMode::None;
};

struct LabProbeDirectResult {
    glm::dvec3 directD{0.0}; // Linear RGB irradiance / pi (before receiver albedo)
    std::vector<bool> lightVisible;
};

// Pure CPU state & reference utilities (zero Vulkan dependency)
bool IsValidLabCaseName(const std::string& name);
const std::vector<std::string>& GetSupportedLabCaseNames();
const char* LabSolverName(LabSolverMode mode);
bool ParseLabSolverName(const std::string& name, LabSolverMode& outMode);
const char* LabInspectName(LabInspectMode mode);
bool ParseLabInspectName(const std::string& name, LabInspectMode& outMode);

// Deterministic progressive R2 exposed-surface anchor sampler (mirrors python/gi_lab/dataset.py).
// Anchors are keyed by (seed, stableId) in object-local coordinates so static surfaces stay rock-solid
// while dynamic objects move smoothly.
bool GenerateLabSurfaceAnchors(const LabState& state, uint32_t count, uint32_t seed,
                               std::vector<LabAnchor>& outAnchors);

// Exact fixed-point-numerator clock functions (f in [0..209], t = f / 60)
double LabRampR(int32_t logicalFrame);
double LabDoorU(int32_t logicalFrame);

// Builds static layout definition for (layoutVersion, worldSeed). worldSeed=0 is room_v1.
LabDefinition BuildLabDefinition(const std::string& layoutVersion = "room_v1", uint32_t worldSeed = 0);

// Pure deterministic state evaluation for a given logical frame and controls.
// Does NOT depend on GPU or previous playback; prevState is attached separately.
LabState EvalLabState(const LabDefinition& def, const std::string& caseName,
                      uint32_t logicalFrame, const LabControls* controls = nullptr);

// Attaches previous-frame transforms onto 'now' (by stableId) and sets previousLogicalFrame / historyReset.
void AttachLabPrevState(LabState& now, const LabState* prev, bool historyReset);

// Computes model matrix T(center) * Ry(yawDeg) * S(fullSize) in double precision, cast to mat4.
glm::mat4 BuildLabBoxModelMatrix(const glm::dvec3& center, const glm::dvec3& fullSize, double yawDeg);

// Exact FP64 OBB slab ray test matching Manual Section 4.4 (separates origin self-hit vs neighbor occlusion).
bool LabRaySegmentOccluded(const LabState& state, const glm::dvec3& origin,
                           const glm::dvec3& target, double eps = 1e-5, uint32_t excludeObjId = 0);

// Exact FP64 calibrated Lambert direct radiance D = E_direct / pi (before receiver albedo) at world point.
LabProbeDirectResult EvalLabDirectAtPoint(const LabState& state, const glm::dvec3& pos,
                                          const glm::dvec3& normal, double eps = 1e-5, uint32_t excludeObjId = 0);

// Checks whether a world point is inside any enabled solid box (used to reject invalid manual edits).
bool IsPointInsideAnyLabObject(const LabState& state, const glm::dvec3& pos, double margin = 1e-3);

// Capture schema 2: FNV-1a 64 over little-endian fields. World includes stable light IDs.
uint64_t ComputeLabWorldKey(const LabState& state);
// Actual rendered matrices (row-major FP32, signed zero canonicalized), then render extent.
uint64_t ComputeLabViewKey(const glm::mat4& view, const glm::mat4& projJittered,
                           uint32_t width, uint32_t height);

// Runs all Section 4.2 & 5.1 CPU unit assertions (11 boxes, exact door z, switch frames, D values, black, maze, spot).
bool RunDynamicGiLabCpuSelfTest(std::string* outReport = nullptr);

} // namespace mnr
