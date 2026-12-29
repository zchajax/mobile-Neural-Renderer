#pragma once

#include "rhi/RhiTypes.h"

#include <string>
#include <unordered_map>
#include <unordered_set>

namespace mnr {

struct RenderTargets;

// Lightweight per-frame named resource blackboard (inspired by UE FRDGBlackboard).
// Decouples producer and consumer passes without growing RenderTargets with per-experiment fields.
// Cleared at the start of every frame so stale handles can never leak across frames or resizes.
class ResourceBlackboard {
public:
    void BeginFrame();
    void SeedFromRenderTargets(const RenderTargets& targets, rhi::TextureHandle backbuffer = {});

    void PublishTexture(const std::string& name, rhi::TextureHandle tex);
    rhi::TextureHandle GetTexture(const std::string& name) const;
    bool HasTexture(const std::string& name) const;

    void PublishBuffer(const std::string& name, rhi::BufferHandle buf);
    rhi::BufferHandle GetBuffer(const std::string& name) const;
    bool HasBuffer(const std::string& name) const;

    void PublishSampler(const std::string& name, rhi::SamplerHandle sampler);
    rhi::SamplerHandle GetSampler(const std::string& name) const;

    // Persistent resources allocated or recreated this frame are flagged so passes can reset temporal state
    void MarkPersistentReset(const std::string& name);
    bool WasPersistentReset(const std::string& name) const;

    // Convenience accessors for core canonical frame resources
    rhi::TextureHandle SceneColor() const { return GetTexture("SceneColor"); }
    rhi::TextureHandle Depth() const { return GetTexture("Depth"); }
    rhi::TextureHandle NormalRoughness() const { return GetTexture("NormalRoughness"); }
    rhi::TextureHandle Albedo() const { return GetTexture("Albedo"); }
    rhi::TextureHandle MotionVectors() const { return GetTexture("MotionVectors"); }
    rhi::TextureHandle AoBuffer() const { return GetTexture("AoBuffer"); }
    rhi::TextureHandle IndirectGi() const { return GetTexture("IndirectGI"); }
    rhi::TextureHandle BloomPing() const { return GetTexture("Bloom.Ping"); }
    rhi::TextureHandle DummyBlack() const { return GetTexture("DummyBlack"); }

    size_t TextureCount() const { return mTextures.size(); }
    size_t BufferCount() const { return mBuffers.size(); }

private:
    std::unordered_map<std::string, rhi::TextureHandle> mTextures;
    std::unordered_map<std::string, rhi::BufferHandle> mBuffers;
    std::unordered_map<std::string, rhi::SamplerHandle> mSamplers;
    std::unordered_set<std::string> mPersistentResets;
};

} // namespace mnr
