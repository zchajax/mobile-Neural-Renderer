#include "render_graph/DebugViewRegistry.h"

#include <algorithm>
#include <cmath>

namespace mnr {

void DebugViewRegistry::BeginFrame() {
    mKnownNames.clear();
    mKnownNames.reserve(mCurrentViews.size());
    for (const auto& v : mCurrentViews) {
        mKnownNames.push_back(v.name);
    }
    mCurrentViews.clear();
}

void DebugViewRegistry::Publish(const std::string& name,
                                rhi::TextureHandle texture,
                                DebugVizMode viz,
                                float scale) {
    if (name.empty() || !texture.IsValid()) return;
    if (!std::isfinite(scale) || scale <= 0.0f) scale = 1.0f;

    for (auto& existing : mCurrentViews) {
        if (existing.name == name) {
            existing.texture = texture;
            existing.viz = viz;
            existing.scale = scale;
            return;
        }
    }
    mCurrentViews.push_back({name, texture, viz, scale});
    if (std::find(mKnownNames.begin(), mKnownNames.end(), name) == mKnownNames.end()) {
        mKnownNames.push_back(name);
    }
}

const PublishedDebugView* DebugViewRegistry::GetActiveSelection() const {
    if (mSelectedName.empty()) return nullptr;
    for (const auto& v : mCurrentViews) {
        if (v.name == mSelectedName && v.texture.IsValid()) {
            return &v;
        }
    }
    return nullptr;
}

} // namespace mnr
