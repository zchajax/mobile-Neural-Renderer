#pragma once

#include "scene/DynamicGiLab.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

struct LabAnchor {
    glm::dvec3 position{0.0};
    glm::dvec3 normal{0.0};
    uint32_t surfaceObjectId = 0;
    double area = 0.0; // Exposed surface area represented by this anchor, in m^2.
};

struct LabSnapshot {
    LabState state; // Scoring queries are state.probes, separate from propagation anchors.
    std::vector<LabAnchor> anchors;
    uint64_t payloadKey = 0; // FNV-1a 64 digest of the verified MNRGI payload bytes.
};

// MNRGI v1, produced by python.gi_lab.snapshot. No RHI dependency.
// On failure out is default-initialized and error describes the rejected input.
bool LoadLabSnapshot(const std::string& path, LabSnapshot& out, std::string& error) noexcept;

} // namespace mnr
