#include "scene/DynamicGiLab.h"
#include "core/Log.h"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace mnr {

namespace {

constexpr double kPiD = 3.14159265358979323846;
constexpr double kDegToRadD = kPiD / 180.0;

// Exact linear RGB diffuse reflectances from Manual Section 2.2
constexpr glm::dvec3 kAlbedoWhite{0.60, 0.60, 0.60};
constexpr glm::dvec3 kAlbedoFloor{0.50, 0.50, 0.50};
constexpr glm::dvec3 kAlbedoRed{0.72, 0.08, 0.06};
constexpr glm::dvec3 kAlbedoGreen{0.08, 0.65, 0.10};
constexpr glm::dvec3 kAlbedoDoor{0.32, 0.32, 0.32};
constexpr glm::dvec3 kAlbedoRedIsoGray{0.214620, 0.214620, 0.214620};
constexpr glm::dvec3 kAlbedoGreenIsoGray{0.489108, 0.489108, 0.489108};

LabObject MakeBoxFromMinMax(uint32_t id, const char* name, const char* role,
                            const glm::dvec3& lo, const glm::dvec3& hi,
                            const glm::dvec3& albedo, bool enabled = true) {
    LabObject o{};
    o.stableId = id;
    o.name = name;
    o.role = role;
    o.center = 0.5 * (lo + hi);
    o.fullSize = hi - lo;
    o.yawDeg = 0.0;
    o.linearAlbedo = albedo;
    o.enabled = enabled;
    o.model = BuildLabBoxModelMatrix(o.center, o.fullSize, o.yawDeg);
    o.prevModel = o.model;
    return o;
}

LabObject MakeBoxFromCenterSize(uint32_t id, const char* name, const char* role,
                                const glm::dvec3& center, const glm::dvec3& fullSize,
                                double yawDeg, const glm::dvec3& albedo, bool enabled = true) {
    LabObject o{};
    o.stableId = id;
    o.name = name;
    o.role = role;
    o.center = center;
    o.fullSize = fullSize;
    o.yawDeg = yawDeg;
    o.linearAlbedo = albedo;
    o.enabled = enabled;
    o.model = BuildLabBoxModelMatrix(o.center, o.fullSize, o.yawDeg);
    o.prevModel = o.model;
    return o;
}

LabLight MakePointLight(const char* id, const glm::dvec3& pos, const glm::dvec3& intensity, bool enabled = true) {
    LabLight l{};
    l.stableId = id;
    l.type = LabLightType::Point;
    l.position = pos;
    l.axis = {0.0, -1.0, 0.0};
    l.intensityRgb = intensity;
    l.softeningSq = 0.04;
    l.enabled = enabled;
    return l;
}

LabLight MakeSpotLight(const char* id, const glm::dvec3& pos, const glm::dvec3& target,
                       const glm::dvec3& intensity, double innerDeg = 15.0, double outerDeg = 25.0,
                       bool enabled = true) {
    LabLight l{};
    l.stableId = id;
    l.type = LabLightType::Spot;
    l.position = pos;
    glm::dvec3 dir = target - pos;
    double len = glm::length(dir);
    l.axis = (len > 1e-12) ? (dir / len) : glm::dvec3(0.0, -1.0, 0.0);
    l.intensityRgb = intensity;
    l.softeningSq = 0.04;
    l.innerAngleDeg = innerDeg;
    l.outerAngleDeg = outerDeg;
    l.innerCos = std::cos(innerDeg * kDegToRadD);
    l.outerCos = std::cos(outerDeg * kDegToRadD);
    l.enabled = enabled;
    return l;
}

LabCameraSpec MakeCamera(const char* id, const glm::dvec3& eye, const glm::dvec3& target) {
    LabCameraSpec c{};
    c.id = id;
    c.eye = eye;
    c.target = target;
    c.up = {0.0, 1.0, 0.0};
    c.fovYDeg = 50.0;
    c.nearPlane = 0.1;
    c.farPlane = 200.0;
    return c;
}

void HashBytes(uint64_t& h, const void* ptr, size_t n) {
    const auto* b = static_cast<const uint8_t*>(ptr);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(b[i]);
        h *= 1099511628211ULL;
    }
}

void HashQuantizedDouble(uint64_t& h, double v) {
    // Quantize to 1e-7 m/units so mathematically identical states produce identical worldKey
    int64_t q = static_cast<int64_t>(std::llround(v * 1e7));
    HashBytes(h, &q, sizeof(q));
}

void HashVec3(uint64_t& h, const glm::dvec3& v) {
    HashQuantizedDouble(h, v.x);
    HashQuantizedDouble(h, v.y);
    HashQuantizedDouble(h, v.z);
}

double SmoothstepD(double edge0, double edge1, double x) {
    double t = std::clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

bool IntersectObbSegment(const LabObject& obj, const glm::dvec3& oWorld,
                         const glm::dvec3& dWorldUnit, double dMax, double eps) {
    // Transform ray into object local orthonormal frame (translation + Ry(yaw)) preserving world t!
    const glm::dvec3 rel = oWorld - obj.center;
    const double rad = -obj.yawDeg * kDegToRadD;
    const double c = std::cos(rad);
    const double s = std::sin(rad);

    // Ry(-yaw) applied to vector v: (c*x + s*z, y, -s*x + c*z)
    const glm::dvec3 oLoc(c * rel.x + s * rel.z, rel.y, -s * rel.x + c * rel.z);
    const glm::dvec3 dLoc(c * dWorldUnit.x + s * dWorldUnit.z, dWorldUnit.y, -s * dWorldUnit.x + c * dWorldUnit.z);
    const glm::dvec3 half = 0.5 * obj.fullSize;

    double tEnter = -1e20;
    double tExit  =  1e20;

    for (int axis = 0; axis < 3; ++axis) {
        const double oa = oLoc[axis];
        const double da = dLoc[axis];
        const double lo = -half[axis];
        const double hi =  half[axis];
        if (std::abs(da) < 1e-14) {
            if (oa < lo || oa > hi) {
                return false;
            }
        } else {
            const double invD = 1.0 / da;
            double t0 = (lo - oa) * invD;
            double t1 = (hi - oa) * invD;
            if (t0 > t1) std::swap(t0, t1);
            if (t0 > tEnter) tEnter = t0;
            if (t1 < tExit)  tExit  = t1;
            if (tEnter > tExit) return false;
        }
    }

    // Reject zero-measure 1D corner/edge kisses consistently with Python FP64 slabs while preserving
    // all finite-thickness neighbor wall occlusions (wall/door thickness >= 0.08 m >> 1e-12 m).
    if (tEnter >= (tExit - 1e-12)) return false;

    // Manual Section 4.4: finite segment occlusion check (tExit > 0 && tEnter < dMax - eps)
    return (tExit > 0.0) && (tEnter < (dMax - eps));
}

bool IsFiniteVec3(const glm::vec3& v) {
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

} // namespace

const std::vector<std::string>& GetSupportedLabCaseNames() {
    static const std::vector<std::string> kCases = {
        "door",
        "black",
        "off-open",
        "off-closed",
        "pan",
        "maze",
        "maze-closed",
        "power",
        "door-step",
        "color",
        "color-gray",
        "spot",
        "panel",
        "box",
        "actor-red",
        "actor-gray",
        "actor-none",
        "add-a",
        "add-b",
        "add-ab",
        "mix"
    };
    return kCases;
}

bool IsValidLabCaseName(const std::string& name) {
    const auto& cases = GetSupportedLabCaseNames();
    return std::find(cases.begin(), cases.end(), name) != cases.end();
}

const char* LabSolverName(LabSolverMode mode) {
    switch (mode) {
        case LabSolverMode::B3:    return "b3";
        case LabSolverMode::N3Gnn: return "n3_gnn";
        case LabSolverMode::None:
        default:
            return "none";
    }
}

bool ParseLabSolverName(const std::string& name, LabSolverMode& outMode) {
    if (name == "none") {
        outMode = LabSolverMode::None;
        return true;
    }
    if (name == "b3") {
        outMode = LabSolverMode::B3;
        return true;
    }
    if (name == "n3_gnn") {
        outMode = LabSolverMode::N3Gnn;
        return true;
    }
    return false;
}

const char* LabInspectName(LabInspectMode mode) {
    switch (mode) {
        case LabInspectMode::DirectD:       return "direct";
        case LabInspectMode::IndirectG:     return "indirect";
        case LabInspectMode::ObjectId:      return "id";
        case LabInspectMode::WorldNormal:   return "normal";
        case LabInspectMode::Depth:         return "depth";
        case LabInspectMode::Albedo:        return "albedo";
        case LabInspectMode::SplitDirectGi: return "split";
        case LabInspectMode::IndirectDir:   return "dir";
        case LabInspectMode::LitFinal:
        default:
            return "final";
    }
}

bool ParseLabInspectName(const std::string& name, LabInspectMode& outMode) {
    if (name == "final")    { outMode = LabInspectMode::LitFinal; return true; }
    if (name == "direct")   { outMode = LabInspectMode::DirectD; return true; }
    if (name == "indirect") { outMode = LabInspectMode::IndirectG; return true; }
    if (name == "id")       { outMode = LabInspectMode::ObjectId; return true; }
    if (name == "normal")   { outMode = LabInspectMode::WorldNormal; return true; }
    if (name == "depth")    { outMode = LabInspectMode::Depth; return true; }
    if (name == "albedo")   { outMode = LabInspectMode::Albedo; return true; }
    if (name == "split")    { outMode = LabInspectMode::SplitDirectGi; return true; }
    if (name == "dir")      { outMode = LabInspectMode::IndirectDir; return true; }
    return false;
}

namespace {

uint64_t SplitMix64(uint64_t& x) {
    uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

double Uniform01(uint64_t& rng) {
    return static_cast<double>(SplitMix64(rng) >> 11) * (1.0 / 9007199254740992.0);
}

} // namespace

bool GenerateLabSurfaceAnchors(const LabState& state, uint32_t count, uint32_t seed,
                               std::vector<LabAnchor>& outAnchors) {
    outAnchors.clear();
    if (count < 16u || count > 512u || state.objects.empty()) return false;

    // Sort objects by stableId for permutation-invariant anchor generation
    std::vector<const LabObject*> sorted;
    sorted.reserve(state.objects.size());
    for (const auto& o : state.objects) {
        if (!o.enabled || o.stableId == 0) continue;
        if (!(o.fullSize.x > 0.0 && o.fullSize.y > 0.0 && o.fullSize.z > 0.0) ||
            !std::isfinite(o.center.x) || !std::isfinite(o.center.y) || !std::isfinite(o.center.z) ||
            !std::isfinite(o.yawDeg)) {
            return false;
        }
        sorted.push_back(&o);
    }
    if (sorted.empty()) return false;
    std::sort(sorted.begin(), sorted.end(), [](const LabObject* a, const LabObject* b) {
        return a->stableId < b->stableId;
    });

    const size_t nObj = sorted.size();
    const size_t nFaces = nObj * 6u;
    std::vector<glm::dvec3> centers(nObj), halves(nObj);
    std::vector<double> cosY(nObj), sinY(nObj);
    for (size_t i = 0; i < nObj; ++i) {
        centers[i] = sorted[i]->center;
        halves[i] = 0.5 * sorted[i]->fullSize;
        const double rad = sorted[i]->yawDeg * kDegToRadD;
        cosY[i] = std::cos(rad);
        sinY[i] = std::sin(rad);
    }

    // Face order: -X, +X, -Y, +Y, -Z, +Z; tangent axes follow dataset.py _FACE_UV
    static constexpr int kFaceAxis[6] = {0, 0, 1, 1, 2, 2};
    static constexpr double kFaceSign[6] = {-1.0, 1.0, -1.0, 1.0, -1.0, 1.0};
    static constexpr int kFaceU[6] = {1, 1, 2, 2, 0, 0};
    static constexpr int kFaceV[6] = {2, 2, 0, 0, 1, 1};
    static constexpr double kR2A = 0.7548776662466927;
    static constexpr double kR2B = 0.5698402909980532;

    std::vector<double> faceArea(nFaces, 0.0);
    std::vector<double> faceExtU(nFaces, 0.0), faceExtV(nFaces, 0.0);
    std::vector<double> shiftU(nFaces, 0.0), shiftV(nFaces, 0.0);
    double totalArea = 0.0;

    for (size_t oi = 0; oi < nObj; ++oi) {
        uint64_t objRng = (static_cast<uint64_t>(seed) << 32) ^ (static_cast<uint64_t>(sorted[oi]->stableId) * 0x9E3779B185EBCA87ULL) ^ 0xA5A5A5A55A5A5A5AULL;
        for (size_t f = 0; f < 6u; ++f) {
            const size_t fi = oi * 6u + f;
            const double eu = halves[oi][kFaceU[f]];
            const double ev = halves[oi][kFaceV[f]];
            faceExtU[fi] = eu;
            faceExtV[fi] = ev;
            faceArea[fi] = 4.0 * eu * ev;
            totalArea += faceArea[fi];
            shiftU[fi] = Uniform01(objRng);
            shiftV[fi] = Uniform01(objRng);
        }
    }
    if (!std::isfinite(totalArea) || totalArea <= 0.0) return false;

    uint64_t phaseRng = static_cast<uint64_t>(seed) ^ 0xD1B54A32D192ED03ULL;
    const double phase = Uniform01(phaseRng);

    auto isDynamicRole = [](const std::string& role) -> bool {
        return role == "door" || role == "panel" || role == "box" ||
               role == "actor_torso" || role == "actor_head";
    };

    auto isClear = [&](const glm::dvec3& pos, uint32_t ownerId, bool ignoreDynamicOccluders) -> bool {
        constexpr double margin = 1e-5;
        for (size_t j = 0; j < nObj; ++j) {
            if (sorted[j]->stableId == ownerId) continue;
            if (ignoreDynamicOccluders && isDynamicRole(sorted[j]->role)) continue;
            const glm::dvec3 rel = pos - centers[j];
            if (std::abs(rel.y) > halves[j].y + margin) continue;
            // Ry(-yaw): (c*dx - s*dz, y, s*dx + c*dz)
            const double lx = cosY[j] * rel.x - sinY[j] * rel.z;
            if (std::abs(lx) > halves[j].x + margin) continue;
            const double lz = sinY[j] * rel.x + cosY[j] * rel.z;
            if (std::abs(lz) <= halves[j].z + margin) return false;
        }
        return true;
    };

    struct Candidate {
        glm::dvec3 pos;
        glm::dvec3 nrm;
        uint32_t ownerId;
    };

    uint32_t budget = std::max(1024u, 2u * count);
    std::vector<std::vector<Candidate>> validPerFace(nFaces);
    std::vector<uint32_t> take(nFaces, 0u);
    double exposedSum = 0.0;
    bool ok = false;

    for (int attempt = 0; attempt < 5; ++attempt) {
        std::vector<uint32_t> draws(nFaces, 16u);
        std::vector<double> exposed(nFaces, 0.0);
        exposedSum = 0.0;

        for (size_t fi = 0; fi < nFaces; ++fi) {
            const size_t oi = fi / 6u;
            const size_t f = fi % 6u;
            const uint32_t d = std::max(16u, static_cast<uint32_t>(std::ceil(static_cast<double>(budget) * (faceArea[fi] / totalArea))));
            draws[fi] = d;
            auto& bucket = validPerFace[fi];
            bucket.clear();
            bucket.reserve(d);

            glm::dvec3 locN(0.0);
            locN[kFaceAxis[f]] = kFaceSign[f];
            const double c = cosY[oi];
            const double s = sinY[oi];
            // Ry(+yaw): (c*x + s*z, y, -s*x + c*z)
            const glm::dvec3 worldN(c * locN.x + s * locN.z, locN.y, -s * locN.x + c * locN.z);
            const uint32_t ownerId = sorted[oi]->stableId;
            const bool ownerDynamic = isDynamicRole(sorted[oi]->role);
            std::vector<Candidate> grossBucket;
            if (ownerDynamic) grossBucket.reserve(d);

            for (uint32_t rank = 0; rank < d; ++rank) {
                const double u = std::fmod(shiftU[fi] + static_cast<double>(rank) * kR2A, 1.0);
                const double v = std::fmod(shiftV[fi] + static_cast<double>(rank) * kR2B, 1.0);
                glm::dvec3 locP = locN * halves[oi];
                locP[kFaceU[f]] = (2.0 * u - 1.0) * faceExtU[fi];
                locP[kFaceV[f]] = (2.0 * v - 1.0) * faceExtV[fi];
                const glm::dvec3 worldP = centers[oi] + glm::dvec3(c * locP.x + s * locP.z, locP.y, -s * locP.x + c * locP.z);
                if (ownerDynamic) grossBucket.push_back({worldP, worldN, ownerId});
                if (isClear(worldP, ownerId, !ownerDynamic)) {
                    bucket.push_back({worldP, worldN, ownerId});
                }
            }
            // Keep static-architecture anchor counts, indices, positions, and cellArea 100% invariant
            // across all dynamic motion (including fully-pocketed sliding doors at f90..f120!).
            if (ownerDynamic) {
                if (bucket.empty()) {
                    bucket = std::move(grossBucket);
                }
                exposed[fi] = 0.5 * faceArea[fi];
            } else {
                exposed[fi] = faceArea[fi] * (static_cast<double>(bucket.size()) / static_cast<double>(d));
            }
            exposedSum += exposed[fi];
        }

        if (!std::isfinite(exposedSum) || exposedSum <= 0.0) return false;

        // Systematic equal-area counts summing to exactly 'count'
        double cdf = 0.0;
        uint32_t prevEdge = 0;
        bool enough = true;
        for (size_t fi = 0; fi < nFaces; ++fi) {
            cdf += exposed[fi];
            const uint32_t edge = std::min(count, static_cast<uint32_t>(std::floor((cdf / exposedSum) * static_cast<double>(count) + phase)));
            take[fi] = (edge >= prevEdge) ? (edge - prevEdge) : 0u;
            prevEdge = edge;
            if (take[fi] > validPerFace[fi].size()) {
                enough = false;
            }
        }
        // Handle any FP64 rounding shortfall on final face with available exposed samples
        while (prevEdge < count) {
            bool added = false;
            for (size_t fi = nFaces; fi-- > 0;) {
                if (take[fi] < validPerFace[fi].size()) {
                    ++take[fi];
                    ++prevEdge;
                    added = true;
                    break;
                }
            }
            if (!added) {
                enough = false;
                break;
            }
        }
        if (enough) {
            ok = true;
            break;
        }
        budget *= 2u;
    }

    if (!ok) return false;

    const double cellArea = exposedSum / static_cast<double>(count);
    outAnchors.reserve(count);
    for (size_t fi = 0; fi < nFaces; ++fi) {
        const auto& bucket = validPerFace[fi];
        for (uint32_t k = 0; k < take[fi]; ++k) {
            outAnchors.push_back({bucket[k].pos, bucket[k].nrm, bucket[k].ownerId, cellArea});
        }
    }
    return outAnchors.size() == count;
}

double LabRampR(int32_t logicalFrame) {
    const int32_t k = std::clamp(logicalFrame - 30, 0, 60);
    return static_cast<double>(k) / 60.0;
}

double LabDoorU(int32_t logicalFrame) {
    // Fixed-point integer numerator guarantees exact symmetry u(60) == u(150) == 0.5!
    const int32_t kUp   = std::clamp(logicalFrame - 30,  0, 60);
    const int32_t kDown = std::clamp(logicalFrame - 120, 0, 60);
    return static_cast<double>(kUp - kDown) / 60.0;
}

glm::mat4 BuildLabBoxModelMatrix(const glm::dvec3& center, const glm::dvec3& fullSize, double yawDeg) {
    const double rad = yawDeg * kDegToRadD;
    const double c = std::cos(rad);
    const double s = std::sin(rad);

    // M = T(center) * Ry(yaw) * S(fullSize)
    // Column 0: ( c*sx, 0, -s*sx, 0)
    // Column 1: ( 0,   sy,  0,    0)
    // Column 2: ( s*sz, 0,  c*sz, 0)
    // Column 3: ( cx,  cy,  cz,   1)
    glm::mat4 m(1.0f);
    m[0] = glm::vec4(static_cast<float>(c * fullSize.x), 0.0f, static_cast<float>(-s * fullSize.x), 0.0f);
    m[1] = glm::vec4(0.0f, static_cast<float>(fullSize.y), 0.0f, 0.0f);
    m[2] = glm::vec4(static_cast<float>(s * fullSize.z), 0.0f, static_cast<float>(c * fullSize.z), 0.0f);
    m[3] = glm::vec4(static_cast<float>(center.x), static_cast<float>(center.y), static_cast<float>(center.z), 1.0f);
    return m;
}

LabDefinition BuildLabDefinition(const std::string& layoutVersion, uint32_t worldSeed) {
    LabDefinition def{};
    def.layoutVersion = layoutVersion.empty() ? "room_v1" : layoutVersion;
    def.worldSeed = worldSeed;

    // Exact 11 base boxes from Manual Section 2.2 (IDs 10..20)
    def.roomObjects = {
        MakeBoxFromMinMax(10, "floor_terrace",      "floor",   {-4.000, -0.20, -4.15}, {6.550, 0.00,  4.15}, kAlbedoFloor),
        MakeBoxFromMinMax(11, "ceiling",            "ceiling", {-0.075,  3.20, -4.15}, {6.550, 3.35,  4.15}, kAlbedoWhite),
        MakeBoxFromMinMax(12, "back_wall",          "wall",    { 6.400,  0.00, -4.15}, {6.550, 3.20,  4.15}, kAlbedoWhite),
        MakeBoxFromMinMax(13, "red_wall",           "wall",    {-0.075,  0.00, -4.15}, {6.400, 3.20, -4.00}, kAlbedoRed),
        MakeBoxFromMinMax(14, "green_wall",         "wall",    {-0.075,  0.00,  4.00}, {6.400, 3.20,  4.15}, kAlbedoGreen),
        MakeBoxFromMinMax(15, "front_wall_neg_z",   "wall",    {-0.075,  0.00, -4.00}, {0.075, 2.40, -0.80}, kAlbedoWhite),
        MakeBoxFromMinMax(16, "lintel",             "wall",    {-0.075,  2.40, -4.00}, {0.075, 3.20,  4.00}, kAlbedoWhite),
        MakeBoxFromMinMax(17, "pocket_outer_skin",  "wall",    {-0.075,  0.00,  0.80}, {-0.040, 2.40, 2.40}, kAlbedoWhite),
        MakeBoxFromMinMax(18, "pocket_inner_skin",  "wall",    { 0.040,  0.00,  0.80}, { 0.075, 2.40, 2.40}, kAlbedoWhite),
        MakeBoxFromMinMax(19, "front_wall_pos_z",   "wall",    {-0.075,  0.00,  2.40}, { 0.075, 2.40, 4.00}, kAlbedoWhite),
        MakeBoxFromMinMax(20, "sliding_door",       "door",    {-0.040,  0.00, -0.80}, { 0.040, 2.40, 0.80}, kAlbedoDoor),
    };

    // Optional architectural partition & dynamic props (IDs 21..25)
    def.partitionWall = MakeBoxFromMinMax(21, "maze_partition", "partition",
                                          {3.000, 0.00, -4.00}, {3.150, 3.20, 2.60}, kAlbedoWhite, false);
    def.rotatingPanel = MakeBoxFromCenterSize(22, "rotating_panel", "panel",
                                              {1.00, 1.10, 0.00}, {0.08, 2.20, 1.60}, 0.0, kAlbedoDoor, false);
    def.slidingBox    = MakeBoxFromCenterSize(23, "sliding_box", "box",
                                              {0.80, 0.60, 0.00}, {0.80, 1.20, 0.80}, 0.0, kAlbedoWhite, false);
    def.actorTorso    = MakeBoxFromCenterSize(24, "actor_torso", "actor_torso",
                                              {1.00, 0.70, 0.00}, {0.40, 1.40, 0.56}, 0.0, kAlbedoRed, false);
    def.actorHead     = MakeBoxFromCenterSize(25, "actor_head", "actor_head",
                                              {1.00, 1.60, 0.00}, {0.36, 0.40, 0.36}, 0.0, kAlbedoWhite, false);

    // Fixed world observation points from Manual Section 2.4
    def.baseProbes = {
        {"P-", {1.60, 0.00, -0.80}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"P+", {1.60, 0.00,  0.80}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"P0", {1.60, 0.00,  0.00}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"Ps", {1.60, 0.00,  2.40}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"Po", {1.60, 1.20,  4.00}, {0.0,  0.0, -1.0}, 14, false, {0.0, 0.0, 0.0}, {0.0, 0.0, -1.0}},
        {"Pd", {5.00, 0.00, -2.40}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"Pr", {2.00, 0.00, -3.20}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"Pg", {2.00, 0.00,  3.20}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"Pa", {0.45, 0.00,  0.00}, {0.0,  1.0,  0.0}, 10, false, {0.0, 0.0, 0.0}, {0.0, 1.0, 0.0}},
        {"Pc", {1.20, 0.95,  0.00}, {1.0,  0.0,  0.0}, 24, true,  {0.20, 0.25, 0.0}, {1.0, 0.0, 0.0}},
    };
    return def;
}

LabState EvalLabState(const LabDefinition& def, const std::string& caseName,
                      uint32_t logicalFrame, const LabControls* controls) {
    LabState st{};
    st.layoutVersion = def.layoutVersion;
    st.caseName = IsValidLabCaseName(caseName) ? caseName : "door";
    st.worldSeed = def.worldSeed;
    st.logicalFrame = logicalFrame;
    st.previousLogicalFrame = logicalFrame;
    st.timeSec = static_cast<double>(logicalFrame) / 60.0;
    st.historyReset = true;
    st.solver = controls ? controls->solver : LabSolverMode::None;

    const int32_t f = static_cast<int32_t>(logicalFrame);
    const double uVal = LabDoorU(f);
    const double rVal = LabRampR(f);

    // Start from the 11 base room boxes
    st.objects = def.roomObjects;

    double doorU = 0.0;
    bool usePartition = false;
    bool usePanel = false;
    double panelYawDeg = 0.0;
    bool useBox = false;
    double boxZ = 0.0;
    bool useActor = false;
    double actorX = 1.00;
    double actorZ = 0.0;
    glm::dvec3 actorTorsoAlbedo = kAlbedoRed;
    bool useGrayWalls = false;

    const LabCameraSpec camC0   = MakeCamera("C0",   {6.00, 1.80, 0.00}, {1.00, 0.75,  0.00});
    const LabCameraSpec camCin  = MakeCamera("Cin",  {5.80, 1.60, 0.00}, {1.60, 1.20,  1.80});
    const LabCameraSpec camCout = MakeCamera("Cout", {1.60, 1.60, 1.60}, {1.60, 1.20,  4.00});
    const LabCameraSpec camCd   = MakeCamera("Cd",   {5.80, 1.50, 1.60}, {5.00, 0.00, -2.40});
    const LabCameraSpec camCa   = MakeCamera("Ca",   {3.40, 1.80, 3.40}, {1.00, 0.80,  0.00});

    st.camera = camC0;

    if (st.caseName == "door") {
        doorU = uVal;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "black") {
        doorU = 1.0;
        // Zero lights
    } else if (st.caseName == "off-open") {
        doorU = 1.0;
        st.camera = camCout;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "off-closed") {
        doorU = 0.0;
        st.camera = camCout;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "pan") {
        doorU = 1.0;
        st.camera = MakeCamera(
            "Pan",
            camCin.eye + (camCout.eye - camCin.eye) * rVal,
            camCin.target + (camCout.target - camCin.target) * rVal);
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "maze") {
        doorU = 1.0;
        usePartition = true;
        st.camera = camCd;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "maze-closed") {
        doorU = 0.0;
        usePartition = true;
        st.camera = camCd;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "power") {
        doorU = 1.0;
        double mult = 0.0;
        if (f >= 30 && f <= 59)       mult = 1.0;
        else if (f >= 60 && f <= 89)  mult = 2.0;
        else if (f >= 90 && f <= 119) mult = 0.0;
        else if (f >= 120 && f <= 149) mult = 1.0;
        else                           mult = 0.0;
        if (mult > 0.0) {
            st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, glm::dvec3(24.0) * mult));
        }
    } else if (st.caseName == "door-step") {
        doorU = (f >= 60 && f <= 119) ? 1.0 : 0.0;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "color" || st.caseName == "color-gray") {
        doorU = 0.0;
        useGrayWalls = (st.caseName == "color-gray");
        const double zL = -2.80 + 5.60 * uVal;
        st.lights.push_back(MakePointLight("L1", {2.00, 1.50, zL}, {16.0, 16.0, 16.0}));
    } else if (st.caseName == "spot") {
        doorU = 0.0;
        const double zT = -2.50 + 5.00 * uVal;
        st.lights.push_back(MakeSpotLight("L2", {2.80, 2.50, 0.0}, {1.40, 0.0, zT}, {36.0, 32.0, 22.0}));
    } else if (st.caseName == "panel") {
        doorU = 1.0;
        usePanel = true;
        panelYawDeg = 90.0 * uVal;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "box") {
        doorU = 1.0;
        useBox = true;
        boxZ = -1.80 + 3.60 * uVal;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "actor-red" || st.caseName == "actor-gray" || st.caseName == "actor-none") {
        doorU = 1.0;
        st.camera = camCa;
        useActor = (st.caseName != "actor-none");
        actorX = 1.00;
        actorZ = -1.60 + 3.20 * uVal;
        actorTorsoAlbedo = (st.caseName == "actor-gray") ? kAlbedoRedIsoGray : kAlbedoRed;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "add-a") {
        doorU = 1.0;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
    } else if (st.caseName == "add-b") {
        doorU = 1.0;
        st.lights.push_back(MakePointLight("L1", {2.00, 1.50, 0.0}, {16.0, 16.0, 16.0}));
    } else if (st.caseName == "add-ab") {
        doorU = 1.0;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
        st.lights.push_back(MakePointLight("L1", {2.00, 1.50, 0.0}, {16.0, 16.0, 16.0}));
    } else if (st.caseName == "mix") {
        doorU = uVal;
        usePanel = true;
        panelYawDeg = 90.0 * LabDoorU(f + 35);
        useActor = true;
        actorX = 2.50;
        actorZ = -1.60 + 3.20 * LabDoorU(f - 15);
        actorTorsoAlbedo = kAlbedoRed;
        st.lights.push_back(MakePointLight("L0", {-1.60, 1.60, 0.0}, {24.0, 24.0, 24.0}));
        st.lights.push_back(MakePointLight("L1", {4.50, 1.80, -2.50 + 5.00 * LabDoorU(f + 20)}, {16.0, 16.0, 16.0}));
    }

    // Apply optional validated manual UI overrides (Section 5.4)
    if (controls && controls->manualOverride) {
        if (std::isfinite(controls->manualDoorOpen)) {
            doorU = std::clamp(static_cast<double>(controls->manualDoorOpen), 0.0, 1.0);
        }
        usePartition = controls->manualPartition;
        st.lights.clear();
        if (controls->manualLight0Enabled && IsFiniteVec3(controls->manualLight0Pos) &&
            IsFiniteVec3(controls->manualLight0Rgb) && std::isfinite(controls->manualLight0Scale) &&
            controls->manualLight0Scale >= 0.0f) {
            glm::dvec3 rgb = glm::max(glm::dvec3(controls->manualLight0Rgb), glm::dvec3(0.0)) *
                             static_cast<double>(controls->manualLight0Scale);
            if (glm::dot(rgb, rgb) > 0.0) {
                st.lights.push_back(MakePointLight("L0", glm::dvec3(controls->manualLight0Pos), rgb));
            }
        }
        if (controls->manualLight1Enabled && IsFiniteVec3(controls->manualLight1Pos) &&
            IsFiniteVec3(controls->manualLight1Rgb) && std::isfinite(controls->manualLight1Scale) &&
            controls->manualLight1Scale >= 0.0f) {
            glm::dvec3 rgb = glm::max(glm::dvec3(controls->manualLight1Rgb), glm::dvec3(0.0)) *
                             static_cast<double>(controls->manualLight1Scale);
            if (glm::dot(rgb, rgb) > 0.0) {
                st.lights.push_back(MakePointLight("L1", glm::dvec3(controls->manualLight1Pos), rgb));
            }
        }
    }

    st.doorOpen = doorU;

    // Update wall colors & door transform inside the 11 base boxes
    for (auto& obj : st.objects) {
        if (useGrayWalls && obj.stableId == 13) obj.linearAlbedo = kAlbedoRedIsoGray;
        if (useGrayWalls && obj.stableId == 14) obj.linearAlbedo = kAlbedoGreenIsoGray;
        if (obj.stableId == 20) {
            obj.center = {0.0, 1.20, 1.60 * doorU};
            obj.fullSize = {0.08, 2.40, 1.60};
            obj.yawDeg = 0.0;
        }
        obj.model = BuildLabBoxModelMatrix(obj.center, obj.fullSize, obj.yawDeg);
        obj.prevModel = obj.model;
    }

    if (usePartition) {
        LabObject p = def.partitionWall;
        p.enabled = true;
        p.model = BuildLabBoxModelMatrix(p.center, p.fullSize, p.yawDeg);
        p.prevModel = p.model;
        st.objects.push_back(std::move(p));
    }
    if (usePanel) {
        LabObject p = def.rotatingPanel;
        p.enabled = true;
        p.yawDeg = panelYawDeg;
        p.model = BuildLabBoxModelMatrix(p.center, p.fullSize, p.yawDeg);
        p.prevModel = p.model;
        st.objects.push_back(std::move(p));
    }
    if (useBox) {
        LabObject b = def.slidingBox;
        b.enabled = true;
        b.center = {0.80, 0.60, boxZ};
        b.model = BuildLabBoxModelMatrix(b.center, b.fullSize, b.yawDeg);
        b.prevModel = b.model;
        st.objects.push_back(std::move(b));
    }
    if (useActor) {
        LabObject torso = def.actorTorso;
        torso.enabled = true;
        torso.center = {actorX, 0.70, actorZ};
        torso.linearAlbedo = actorTorsoAlbedo;
        torso.model = BuildLabBoxModelMatrix(torso.center, torso.fullSize, torso.yawDeg);
        torso.prevModel = torso.model;
        st.objects.push_back(std::move(torso));

        LabObject head = def.actorHead;
        head.enabled = true;
        head.center = {actorX, 1.60, actorZ};
        head.model = BuildLabBoxModelMatrix(head.center, head.fullSize, head.yawDeg);
        head.prevModel = head.model;
        st.objects.push_back(std::move(head));
    }

    // Reject manual lights placed inside any solid box (Section 5.4)
    if (controls && controls->manualOverride) {
        st.lights.erase(
            std::remove_if(st.lights.begin(), st.lights.end(), [&](const LabLight& l) {
                return IsPointInsideAnyLabObject(st, l.position, 1e-3);
            }),
            st.lights.end());
    }

    // Populate active probes (skip Pc if actor torso is not present)
    st.probes.clear();
    for (const auto& bp : def.baseProbes) {
        if (bp.attachedToObject) {
            bool found = false;
            for (const auto& obj : st.objects) {
                if (obj.stableId == bp.surfaceObjectId) {
                    LabProbeSpec pr = bp;
                    pr.position = obj.center + bp.localPos;
                    pr.normal = bp.localNormal;
                    st.probes.push_back(pr);
                    found = true;
                    break;
                }
            }
            (void)found;
        } else {
            st.probes.push_back(bp);
        }
    }

    st.worldKey = ComputeLabWorldKey(st);
    st.physicalStateVersion = st.worldKey;
    return st;
}

void AttachLabPrevState(LabState& now, const LabState* prev, bool historyReset) {
    now.historyReset = historyReset || (prev == nullptr);
    if (now.historyReset) {
        now.previousLogicalFrame = now.logicalFrame;
        for (auto& obj : now.objects) {
            obj.prevModel = obj.model;
        }
        return;
    }

    now.previousLogicalFrame = prev->logicalFrame;
    std::unordered_map<uint32_t, glm::mat4> prevById;
    prevById.reserve(prev->objects.size());
    for (const auto& po : prev->objects) {
        prevById[po.stableId] = po.model;
    }
    for (auto& obj : now.objects) {
        auto it = prevById.find(obj.stableId);
        obj.prevModel = (it != prevById.end()) ? it->second : obj.model;
    }
}

bool LabRaySegmentOccluded(const LabState& state, const glm::dvec3& origin,
                           const glm::dvec3& target, double eps, uint32_t excludeObjId) {
    const glm::dvec3 seg = target - origin;
    const double dSeg = glm::length(seg);
    if (dSeg <= eps) return false;
    const glm::dvec3 dirUnit = seg / dSeg;
    for (const auto& obj : state.objects) {
        if (!obj.enabled) continue;
        if (excludeObjId != 0 && obj.stableId == excludeObjId) continue;
        if (IntersectObbSegment(obj, origin, dirUnit, dSeg, eps)) {
            return true;
        }
    }
    return false;
}

LabProbeDirectResult EvalLabDirectAtPoint(const LabState& state, const glm::dvec3& pos,
                                          const glm::dvec3& normal, double eps, uint32_t excludeObjId) {
    LabProbeDirectResult res{};
    res.lightVisible.resize(state.lights.size(), false);
    const double nLen = glm::length(normal);
    if (nLen < 1e-12) return res;
    const glm::dvec3 nUnit = normal / nLen;
    const glm::dvec3 rayOrigin = pos + eps * nUnit;

    for (size_t i = 0; i < state.lights.size(); ++i) {
        const auto& l = state.lights[i];
        if (!l.enabled) continue;
        const glm::dvec3 v = l.position - pos;
        const double d2 = glm::dot(v, v);
        if (d2 <= 1e-12) continue;
        const double d = std::sqrt(d2);
        const glm::dvec3 lDir = v / d;
        const double cosTheta = std::max(glm::dot(nUnit, lDir), 0.0);
        if (cosTheta <= 0.0) continue;

        double spotFactor = 1.0;
        if (l.type == LabLightType::Spot) {
            const double cosSpot = glm::dot(l.axis, -lDir);
            spotFactor = SmoothstepD(l.outerCos, l.innerCos, cosSpot);
            if (spotFactor <= 0.0) continue;
        }

        const bool occluded = LabRaySegmentOccluded(state, rayOrigin, l.position, eps, excludeObjId);
        res.lightVisible[i] = !occluded;
        if (!occluded) {
            const double denom = kPiD * (d2 + l.softeningSq);
            res.directD += l.intensityRgb * (cosTheta * spotFactor / denom);
        }
    }
    return res;
}

bool IsPointInsideAnyLabObject(const LabState& state, const glm::dvec3& pos, double margin) {
    for (const auto& obj : state.objects) {
        if (!obj.enabled) continue;
        const glm::dvec3 rel = pos - obj.center;
        const double rad = -obj.yawDeg * kDegToRadD;
        const double c = std::cos(rad);
        const double s = std::sin(rad);
        const glm::dvec3 loc(c * rel.x + s * rel.z, rel.y, -s * rel.x + c * rel.z);
        const glm::dvec3 half = 0.5 * obj.fullSize + glm::dvec3(margin);
        if (std::abs(loc.x) <= half.x && std::abs(loc.y) <= half.y && std::abs(loc.z) <= half.z) {
            return true;
        }
    }
    return false;
}

uint64_t ComputeLabWorldKey(const LabState& state) {
    uint64_t h = 14695981039346656037ULL;
    HashBytes(h, state.layoutVersion.data(), state.layoutVersion.size());
    HashBytes(h, &state.worldSeed, sizeof(state.worldSeed));
    uint32_t nObj = static_cast<uint32_t>(state.objects.size());
    HashBytes(h, &nObj, sizeof(nObj));
    for (const auto& o : state.objects) {
        HashBytes(h, &o.stableId, sizeof(o.stableId));
        HashVec3(h, o.center);
        HashVec3(h, o.fullSize);
        HashQuantizedDouble(h, o.yawDeg);
        HashVec3(h, o.linearAlbedo);
    }
    uint32_t nLight = static_cast<uint32_t>(state.lights.size());
    HashBytes(h, &nLight, sizeof(nLight));
    for (const auto& l : state.lights) {
        // A renamed light selects a different per-light random stream. Prefix the UTF-8 byte count.
        const uint32_t idBytes = static_cast<uint32_t>(l.stableId.size());
        HashBytes(h, &idBytes, sizeof(idBytes));
        HashBytes(h, l.stableId.data(), idBytes);
        uint32_t lt = static_cast<uint32_t>(l.type);
        HashBytes(h, &lt, sizeof(lt));
        HashVec3(h, l.position);
        HashVec3(h, l.axis);
        HashVec3(h, l.intensityRgb);
        HashQuantizedDouble(h, l.softeningSq);
        HashQuantizedDouble(h, l.innerCos);
        HashQuantizedDouble(h, l.outerCos);
    }
    return h;
}

uint64_t ComputeLabViewKey(const glm::mat4& view, const glm::mat4& projJittered,
                           uint32_t width, uint32_t height) {
    uint64_t h = 14695981039346656037ULL;
    for (const auto* matrix : {&view, &projJittered}) {
        for (int row = 0; row < 4; ++row) {
            for (int col = 0; col < 4; ++col) {
                // JSON readers may parse "-0" as integer zero. Hash in the exported row order.
                const float v = (*matrix)[col][row];
                const float canonical = v == 0.0f ? 0.0f : v;
                HashBytes(h, &canonical, sizeof(canonical));
            }
        }
    }
    HashBytes(h, &width, sizeof(width));
    HashBytes(h, &height, sizeof(height));
    return h;
}

bool RunDynamicGiLabCpuSelfTest(std::string* outReport) {
    std::ostringstream log;
    bool allOk = true;
    auto check = [&](const char* name, bool cond, const std::string& detail) {
        log << (cond ? "  [PASS] " : "  [FAIL] ") << name << " | " << detail << "\n";
        if (!cond) {
            allOk = false;
            MNR_LOG_ERROR("DynamicGiLab SelfTest FAIL [%s]: %s", name, detail.c_str());
        }
    };

    const LabDefinition def = BuildLabDefinition("room_v1", 0);

    // 1. Base room_v1 has exactly 11 unique valid boxes
    const LabState s0 = EvalLabState(def, "door", 0);
    std::unordered_set<uint32_t> ids;
    bool sizesOk = true;
    for (const auto& o : s0.objects) {
        ids.insert(o.stableId);
        if (!(o.fullSize.x > 0.0 && o.fullSize.y > 0.0 && o.fullSize.z > 0.0) ||
            !std::isfinite(o.center.x) || !std::isfinite(o.center.y) || !std::isfinite(o.center.z)) {
            sizesOk = false;
        }
    }
    check("11 base boxes unique & finite",
          s0.objects.size() == 11 && ids.size() == 11 && sizesOk,
          "count=" + std::to_string(s0.objects.size()));

    // 2. Five key frames door positions + f60 vs f150 worldKey parity & opposite prevModel
    const uint32_t kFrames[5] = {0, 60, 90, 150, 180};
    const double kExpZ[5] = {0.0, 0.8, 1.6, 0.8, 0.0};
    bool fiveOk = true;
    std::ostringstream fdet;
    for (int i = 0; i < 5; ++i) {
        LabState st = EvalLabState(def, "door", kFrames[i]);
        double dz = -999.0;
        for (const auto& o : st.objects) {
            if (o.stableId == 20) dz = o.center.z;
        }
        if (std::abs(dz - kExpZ[i]) > 1e-12) fiveOk = false;
        fdet << "f" << kFrames[i] << ":z=" << dz << " ";
    }
    check("door 5-frame positions (0/60/90/150/180)", fiveOk, fdet.str());

    LabState s59  = EvalLabState(def, "door", 59);
    LabState s60  = EvalLabState(def, "door", 60);
    LabState s149 = EvalLabState(def, "door", 149);
    LabState s150 = EvalLabState(def, "door", 150);
    AttachLabPrevState(s60, &s59, false);
    AttachLabPrevState(s150, &s149, false);
    double z59 = 0.0, z149 = 0.0;
    for (const auto& o : s60.objects)  if (o.stableId == 20) z59  = o.prevModel[3][2];
    for (const auto& o : s150.objects) if (o.stableId == 20) z149 = o.prevModel[3][2];
    check("f60 vs f150 identical worldKey & opposite prevDoorZ",
          s60.worldKey == s150.worldKey &&
          std::abs(z59 - (1.6 * 29.0 / 60.0)) < 1e-5 &&
          std::abs(z149 - (1.6 * 31.0 / 60.0)) < 1e-5,
          "z59=" + std::to_string(z59) + ", z149=" + std::to_string(z149));

    // 3. Exact analytic direct irradiance & exact switch frames (45/46, 75/76, 134/135, 164/165)
    constexpr double kExpD = 0.24733855835353943;
    const glm::dvec3 pNeg(1.60, 0.0, -0.80);
    const glm::dvec3 pPos(1.60, 0.0,  0.80);
    const glm::dvec3 pS(1.60, 0.0, 2.40);
    const glm::dvec3 up(0.0, 1.0, 0.0);

    const auto d60Neg = EvalLabDirectAtPoint(s60, pNeg, up);
    const auto d60Pos = EvalLabDirectAtPoint(s60, pPos, up);
    const auto d60Ps  = EvalLabDirectAtPoint(s60, pS,   up);
    check("door f60 analytic D (P-=0.24733856, P+=0, Ps=0)",
          std::abs(d60Neg.directD.r - kExpD) < 1e-10 &&
          d60Pos.directD.r == 0.0 && d60Ps.directD.r == 0.0,
          "P-=" + std::to_string(d60Neg.directD.r) + " P+=" + std::to_string(d60Pos.directD.r));

    auto visAt = [&](uint32_t frame, const glm::dvec3& pt) -> bool {
        LabState st = EvalLabState(def, "door", frame);
        auto r = EvalLabDirectAtPoint(st, pt, up);
        return !r.lightVisible.empty() && r.lightVisible[0];
    };
    const bool swOk =
        (!visAt(45, pNeg) && visAt(46, pNeg) && visAt(164, pNeg) && !visAt(165, pNeg)) &&
        (!visAt(75, pPos) && visAt(76, pPos) && visAt(134, pPos) && !visAt(135, pPos));
    check("exact switch frames P-(45/46,164/165) & P+(75/76,134/135)", swOk,
          swOk ? "all 8 boundary frames exact" : "mismatch");

    // 4. Negative controls: black, door f0, maze Pd, Cout Po
    const LabState sBlk = EvalLabState(def, "black", 0);
    const LabState sMz  = EvalLabState(def, "maze", 0);
    const LabState sOo  = EvalLabState(def, "off-open", 0);
    const LabState sOc  = EvalLabState(def, "off-closed", 0);
    const auto dBlk  = EvalLabDirectAtPoint(sBlk, pNeg, up);
    const auto dDoor0 = EvalLabDirectAtPoint(s0, pNeg, up);
    const auto dMaze = EvalLabDirectAtPoint(sMz, {5.0, 0.0, -2.4}, up);
    const auto dOoPo = EvalLabDirectAtPoint(sOo, {1.6, 1.2, 4.0}, {0.0, 0.0, -1.0});
    const auto dOcPo = EvalLabDirectAtPoint(sOc, {1.6, 1.2, 4.0}, {0.0, 0.0, -1.0});
    check("zero-direct invariants (black, door f0, maze Pd, Cout Po)",
          glm::length(dBlk.directD) == 0.0 && glm::length(dDoor0.directD) == 0.0 &&
          glm::length(dMaze.directD) == 0.0 && glm::length(dOoPo.directD) == 0.0 &&
          glm::length(dOcPo.directD) == 0.0,
          "all strictly 0.0");

    // 5. Pan keeps constant worldKey while moving camera; spot f60 matches manual value
    const LabState sPan0  = EvalLabState(def, "pan", 0);
    const LabState sPan90 = EvalLabState(def, "pan", 90);
    const LabState sSpot  = EvalLabState(def, "spot", 60);
    const auto dSpot = EvalLabDirectAtPoint(sSpot, {1.40, 0.0, 0.0}, up);
    const bool spotOk =
        std::abs(dSpot.directD.r - 1.211901) < 1e-5 &&
        std::abs(dSpot.directD.g - 1.077245) < 1e-5 &&
        std::abs(dSpot.directD.b - 0.740606) < 1e-5;
    check("pan worldKey constant & spot f60 analytic D",
          sPan0.worldKey == sPan90.worldKey && glm::length(sPan0.camera.eye - sPan90.camera.eye) > 1.0 && spotOk,
          "spot=(" + std::to_string(dSpot.directD.r) + "," + std::to_string(dSpot.directD.g) + "," + std::to_string(dSpot.directD.b) + ")");

    // Schema 2 golden vectors, also checked by python/gi_lab/test_capture.py.
    LabState renamed = s60;
    if (!renamed.lights.empty()) renamed.lights.front().stableId = "L1";
    check("worldKey includes stable light ID",
          s60.worldKey == 0x7546a43c8cff347dULL && ComputeLabWorldKey(renamed) == 0xe1bfbd47273c6f7eULL,
          "door f60 L0 vs L1");
    glm::mat4 view(1.0f), proj(0.0f);
    view[3][0] = -2.5f;
    view[0][2] = -0.0f;
    proj[0][0] = 1.25f;
    proj[1][1] = -2.0f;
    proj[2] = glm::vec4(0.125f, -0.25f, 0.125f, -1.0f);
    proj[3][2] = 0.25f;
    const uint64_t key = ComputeLabViewKey(view, proj, 321, 181);
    check("viewKey row-major FP32 + render extent",
          key == 0x32f6c09e06e4b6baULL && key != ComputeLabViewKey(view, proj, 320, 181),
          "signed zero, translation, jitter, odd extent");

    // 6. M8 Solver/Inspect parsers & deterministic surface anchor sampler
    LabSolverMode sm = LabSolverMode::None;
    LabInspectMode im = LabInspectMode::LitFinal;
    const bool parseOk =
        ParseLabSolverName("none", sm) && sm == LabSolverMode::None &&
        ParseLabSolverName("b3", sm) && sm == LabSolverMode::B3 &&
        ParseLabSolverName("n3_gnn", sm) && sm == LabSolverMode::N3Gnn &&
        !ParseLabSolverName("invalid_solver", sm) &&
        ParseLabInspectName("split", im) && im == LabInspectMode::SplitDirectGi &&
        ParseLabInspectName("dir", im) && im == LabInspectMode::IndirectDir &&
        ParseLabInspectName("indirect", im) && im == LabInspectMode::IndirectG &&
        !ParseLabInspectName("bad_mode", im);
    check("Lab solver/inspect name parsers", parseOk, "none|b3|n3_gnn and final..dir");

    std::vector<LabAnchor> ancA, ancB;
    LabState s60Perm = s60;
    std::reverse(s60Perm.objects.begin(), s60Perm.objects.end());
    const bool ancGenOk = GenerateLabSurfaceAnchors(s60, 192u, 0u, ancA) &&
                          GenerateLabSurfaceAnchors(s60Perm, 192u, 0u, ancB);
    bool ancValid = ancGenOk && ancA.size() == 192u && ancB.size() == 192u;
    if (ancValid) {
        for (size_t i = 0; i < ancA.size(); ++i) {
            if (!std::isfinite(ancA[i].area) || ancA[i].area <= 0.0 ||
                std::abs(glm::length(ancA[i].normal) - 1.0) > 1e-6 ||
                ancA[i].surfaceObjectId != ancB[i].surfaceObjectId ||
                glm::length(ancA[i].position - ancB[i].position) > 1e-12) {
                ancValid = false;
                break;
            }
        }
    }
    check("GenerateLabSurfaceAnchors deterministic & order-invariant (192)",
          ancValid, "count=" + std::to_string(ancA.size()));

    // Verify static architecture anchors stay 100% locked across the entire door cycle (including f89->f90 pocket!)
    bool staticLockOk = ancValid;
    uint32_t staticTotal = 0u, staticMinMatched = 192u;
    if (ancValid) {
        for (size_t i = 0; i < 192u; ++i) {
            if (ancA[i].surfaceObjectId < 20u) ++staticTotal;
        }
        for (uint32_t tf : {0u, 50u, 89u, 90u, 120u, 121u}) {
            const LabState st = EvalLabState(def, "door", tf);
            std::vector<LabAnchor> ancT;
            if (!GenerateLabSurfaceAnchors(st, 192u, 0u, ancT) || ancT.size() != 192u) {
                staticLockOk = false;
                break;
            }
            uint32_t matched = 0u;
            for (size_t i = 0; i < 192u; ++i) {
                if (ancA[i].surfaceObjectId < 20u &&
                    ancT[i].surfaceObjectId == ancA[i].surfaceObjectId &&
                    glm::length(ancT[i].position - ancA[i].position) < 1e-12 &&
                    std::abs(ancT[i].area - ancA[i].area) < 1e-12) {
                    ++matched;
                }
            }
            staticMinMatched = std::min(staticMinMatched, matched);
            if (matched != staticTotal) staticLockOk = false;
        }
    }
    check("Static architecture anchors locked across full door cycle (f0/50/60/89/90/120/121)",
          staticLockOk && staticTotal >= 180u,
          std::to_string(staticMinMatched) + "/" + std::to_string(staticTotal));

    if (outReport) *outReport = log.str();
    return allOk;
}

} // namespace mnr
