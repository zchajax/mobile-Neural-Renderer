#include "research/LabSnapshot.h"

#include <array>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <locale>
#include <set>
#include <sstream>
#include <string_view>
#include <system_error>
#include <utility>

namespace mnr {
namespace {

constexpr uint32_t kMaxBytes = 256 * 1024;
constexpr double kTolerance = 1e-8;

bool Decimal(std::string_view text, uint32_t& value) {
    if (text.empty() || (text.size() > 1 && text.front() == '0')) return false;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

// One complete LF-terminated record, one space between fields. A failed read
// poisons the row, so no partially parsed count can be used for allocation.
class Row {
public:
    Row(std::string_view& input, std::string_view tag) {
        const auto n = input.find('\n');
        if (n == 0 || n > 1024 || input[n - 1] == ' ') return;
        rest = input.substr(0, n);
        input.remove_prefix(n + 1);
        valid = true;
        if (Word() != tag) valid = false;
    }

    bool Done() const { return valid && rest.empty(); }

    std::string_view Word() {
        if (!valid) return {};
        const auto space = rest.find(' ');
        const auto token = rest.substr(0, space);
        rest.remove_prefix(space == rest.npos ? rest.size() : space + 1);
        if (token.empty() || token.size() > 48) valid = false;
        return token;
    }

    std::string Name() {
        constexpr auto letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        const auto text = Word();
        if (text.find_first_of(letters) != 0 ||
            text.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") != text.npos)
            valid = false;
        return std::string(text);
    }

    uint32_t UInt(uint32_t lo, uint32_t hi) {
        uint32_t n = 0;
        if (!Decimal(Word(), n) || n < lo || n > hi) valid = false;
        return n;
    }

    double Real(double lo, double hi) {
        // C++17 mobile libc++ versions do not all provide floating-point from_chars.
        const auto text = Word();
        if (text.empty() || text.front() == '+' ||
            text.find_first_not_of("-0123456789.eE+") != text.npos) {
            valid = false;
            return 0;
        }
        std::istringstream field{std::string(text)};
        field.imbue(std::locale::classic());
        double x = 0;
        if (!(field >> std::noskipws >> x) || !field.eof() || !std::isfinite(x) || x < lo || x > hi ||
            (x == 0 && text != "0" && text != "-0")) valid = false;
        return x;
    }

    glm::dvec3 Vec(double lo = -64, double hi = 64) {
        return {Real(lo, hi), Real(lo, hi), Real(lo, hi)};
    }

    glm::dvec3 Unit() {
        const auto n = Vec();
        if (std::abs(glm::length(n) - 1) > kTolerance) valid = false;
        return n;
    }

private:
    std::string_view rest;
    bool valid = false;
};

bool ChecksumMatches(std::string_view data, std::string_view expected, uint64_t& outHash) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : data) h = (h ^ c) * 1099511628211ULL;
    outHash = h;
    char hex[17];
    std::snprintf(hex, sizeof(hex), "%016llx", static_cast<unsigned long long>(h));
    return expected == hex;
}

// Use the original double-precision OBB, never its rounded raster matrix.
bool OnExposedFace(const LabState& st, uint32_t owner, const glm::dvec3& p, const glm::dvec3& n) {
    bool found = false;
    for (const auto& o : st.objects) {
        const double yaw = glm::radians(o.yawDeg);
        const double c = std::cos(yaw), s = std::sin(yaw);
        auto local = [&](const glm::dvec3& v) {
            return glm::dvec3(c * v.x - s * v.z, v.y, s * v.x + c * v.z);
        };
        const auto q = local(p - o.center);
        const auto half = .5 * o.fullSize;
        if (o.stableId != owner) {
            if (glm::all(glm::lessThanEqual(glm::abs(q), half + glm::dvec3(1e-6)))) return false;
            continue;
        }
        const auto axis = local(n);
        for (int i = 0; i < 3; ++i) {
            if (std::abs(axis[i]) <= kTolerance) {
                if (std::abs(q[i]) > half[i] + kTolerance) return false;
            } else {
                if (found || std::abs(std::abs(axis[i]) - 1) > kTolerance ||
                    std::abs(q[i] - std::copysign(half[i], axis[i])) > kTolerance) return false;
                found = true;
            }
        }
    }
    return found;
}

} // namespace

bool LoadLabSnapshot(const std::string& path, LabSnapshot& out, std::string& error) noexcept try {
    out = {};
    error.clear();
    auto fail = [&](const char* message) { error = message; return false; };
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return fail("Cannot open lab snapshot");
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > kMaxBytes) return fail("Invalid snapshot file length");
    std::string bytes(static_cast<size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(size)) ||
        file.peek() != std::char_traits<char>::eof() || file.bad()) return fail("Snapshot read failed");

    std::string_view input(bytes);
    Row header(input, "MNRGI");
    header.UInt(1, 1);
    const auto length = header.UInt(1, kMaxBytes);
    const auto digest = header.Word();
    if (!header.Done() || length != input.size()) return fail("Invalid MNRGI version, header or payload length");
    uint64_t payloadHash = 0;
    if (!ChecksumMatches(input, digest, payloadHash)) return fail("Snapshot checksum mismatch");

    LabSnapshot result;
    result.payloadKey = payloadHash;
    auto& st = result.state;
    Row meta(input, "STATE");
    st.layoutVersion = meta.Name();
    st.caseName = meta.Name();
    const bool maze = st.layoutVersion == "room_v1" && st.caseName == "maze";
    st.worldSeed = maze ? meta.UInt(0, 0) : meta.UInt(10000, 49999);
    st.logicalFrame = meta.UInt(0, maze ? LabControls::kSequenceLength - 1 : 3);
    st.doorOpen = meta.Real(0, 1);
    const auto objectCount = meta.UInt(1, 64);
    const auto lightCount = meta.UInt(0, 16);
    const auto queryCount = meta.UInt(1, 256);
    const auto anchorCount = meta.UInt(1, 512);
    if (!meta.Done()) return fail("Invalid snapshot state or counts");
    st.objects.reserve(objectCount);
    st.lights.reserve(lightCount);
    st.probes.reserve(queryCount);
    result.anchors.reserve(anchorCount);

    Row camera(input, "CAMERA");
    auto& cam = st.camera;
    cam.id = camera.Name();
    cam.eye = camera.Vec();
    cam.target = camera.Vec();
    cam.up = camera.Unit();
    cam.fovYDeg = camera.Real(10, 120);
    cam.nearPlane = camera.Real(.01, 1);
    cam.farPlane = camera.Real(2, 1000);
    const auto forward = cam.target - cam.eye;
    if (!camera.Done() || glm::length(forward) < .01 ||
        glm::length(glm::cross(forward, cam.up)) < .01 * glm::length(forward))
        return fail("Invalid snapshot camera");

    std::set<uint32_t> objectIds;
    for (uint32_t i = 0; i < objectCount; ++i) {
        Row row(input, "OBB");
        auto& o = st.objects.emplace_back();
        o.stableId = row.UInt(1, 65535);
        o.name = row.Name();
        o.role = row.Name();
        o.center = row.Vec();
        o.fullSize = row.Vec(1e-4, 64);
        o.yawDeg = row.Real(-720, 720);
        o.linearAlbedo = row.Vec(0, 1);
        if (!row.Done() || !objectIds.insert(o.stableId).second) return fail("Invalid or duplicate snapshot OBB");
        o.model = BuildLabBoxModelMatrix(o.center, o.fullSize, o.yawDeg);
    }
    if (IsPointInsideAnyLabObject(st, cam.eye, cam.nearPlane)) return fail("Snapshot camera intersects geometry");

    std::set<uint32_t> lightIds;
    for (uint32_t i = 0; i < lightCount; ++i) {
        Row row(input, "LIGHT");
        auto& l = st.lights.emplace_back();
        l.stableId = row.Name();
        const auto kind = row.Word();
        l.position = row.Vec();
        l.axis = row.Unit();
        // DirectD can be displayed in RGBA16F. Even 16 coincident sources
        // are bounded by 16 * 128 / (pi * .02) < 32600 per channel.
        l.intensityRgb = row.Vec(0, 128);
        l.softeningSq = row.Real(.02, 4);
        l.innerAngleDeg = row.Real(0, 180);
        l.outerAngleDeg = row.Real(0, 180);
        uint32_t id = 0;
        if (!row.Done() || l.stableId.front() != 'L' || !Decimal(std::string_view(l.stableId).substr(1), id) ||
            id > 15 || !lightIds.insert(id).second || (kind != "point" && kind != "spot") ||
            IsPointInsideAnyLabObject(st, l.position)) return fail("Invalid or duplicate snapshot light");
        l.enabled = true;
        l.type = kind == "spot" ? LabLightType::Spot : LabLightType::Point;
        l.innerCos = std::cos(glm::radians(l.innerAngleDeg));
        l.outerCos = std::cos(glm::radians(l.outerAngleDeg));
        if (l.type == LabLightType::Spot && (l.outerAngleDeg > 90 || l.innerCos - l.outerCos < 1e-5))
            return fail("Invalid snapshot spotlight cone");
    }

    std::set<std::array<double, 3>> points;
    for (uint32_t i = 0; i < queryCount + anchorCount; ++i) {
        const bool query = i < queryCount;
        Row row(input, query ? "QUERY" : "ANCHOR");
        const auto owner = row.UInt(1, 65535);
        const auto p = row.Vec();
        const auto n = row.Unit();
        const double area = query ? 0 : row.Real(1e-8, 16384);
        if (!row.Done() || !OnExposedFace(st, owner, p, n) || !points.insert({p.x, p.y, p.z}).second)
            return fail(query ? "Invalid or duplicate snapshot query" : "Invalid or duplicate snapshot anchor");
        if (query) {
            auto& probe = st.probes.emplace_back();
            probe.name = "Q" + std::to_string(i);
            probe.position = p;
            probe.normal = n;
            probe.surfaceObjectId = owner;
        } else {
            result.anchors.push_back({p, n, owner, area});
        }
    }
    if (!input.empty()) return fail("Unexpected data after snapshot anchors");
    AttachLabPrevState(st, nullptr, true);
    st.timeSec = static_cast<double>(st.logicalFrame) / 60.0;
    st.solver = LabSolverMode::None;
    st.worldKey = ComputeLabWorldKey(st);
    st.physicalStateVersion = st.worldKey;
    out = std::move(result);
    return true;
} catch (...) {
    error = "Snapshot failed";
    return false;
}

} // namespace mnr
