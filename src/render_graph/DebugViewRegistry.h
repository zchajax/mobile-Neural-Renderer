#pragma once

#include "rhi/RhiTypes.h"

#include <cstdint>
#include <string>
#include <vector>

namespace mnr {

// Visualization transform applied by CompositePass when inspecting a custom published texture.
enum class DebugVizMode : uint8_t {
    HdrTonemap = 0,     // Apply exposure + active tonemapper + sRGB (ideal for HDR lighting/GI)
    LinearToSrgb = 1,   // Clamp [0,1] + LinearToSrgb (ideal for linear albedo / irradiance)
    RawSrgb = 2,        // Direct clamp [0,1] (already sRGB or heatmap)
    GrayscaleLinear = 3,// Replicate .r + LinearToSrgb (ideal for AO / masks / scalar fields)
    SignedNormal = 4,   // xyz * 0.5 + 0.5 (ideal for world normals / directions)
    HeatmapScaled = 5,  // HeatColor(length(rgb) * scale) (ideal for residuals / errors / gradients)
};

struct PublishedDebugView {
    std::string name;
    rhi::TextureHandle texture;
    DebugVizMode viz = DebugVizMode::HdrTonemap;
    float scale = 1.0f;
};

// Lightweight per-frame registry inspired by NVIDIA Falcor's RenderGraph output inspector.
// Any pass or IResearchModule can publish arbitrary intermediate textures for viewport inspection
// without modifying CompositePass, composite.frag.hlsl, Types.h, or ImGuiOverlay.
class DebugViewRegistry {
public:
    // Called once per frame before ExecuteAll: clears active texture handles (preventing stale handles
    // across resizes/scene switches) while keeping the previous frame's view name list for stable UI display.
    void BeginFrame();

    // Publish an inspectable 2D sampled texture for the current frame.
    // Overwrites any earlier entry with the same name within the same frame.
    void Publish(const std::string& name,
                 rhi::TextureHandle texture,
                 DebugVizMode viz = DebugVizMode::HdrTonemap,
                 float scale = 1.0f);

    // Select a custom published view by exact name (empty string = disabled -> use built-in DebugViewMode).
    void Select(const std::string& name) { mSelectedName = name; }
    void ClearSelection() { mSelectedName.clear(); }

    const std::string& GetSelectedName() const { return mSelectedName; }
    bool HasSelection() const { return !mSelectedName.empty(); }

    // Returns the active published entry if selected AND published with a valid handle this frame; else nullptr.
    const PublishedDebugView* GetActiveSelection() const;

    const std::vector<PublishedDebugView>& GetCurrentFrameViews() const { return mCurrentViews; }
    const std::vector<std::string>& GetKnownViewNames() const { return mKnownNames; }

private:
    std::string mSelectedName;
    std::vector<PublishedDebugView> mCurrentViews;
    std::vector<std::string> mKnownNames;
};

} // namespace mnr
