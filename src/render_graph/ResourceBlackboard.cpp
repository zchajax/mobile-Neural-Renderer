#include "render_graph/ResourceBlackboard.h"
#include "render_graph/RenderPass.h"

namespace mnr {

void ResourceBlackboard::BeginFrame() {
    mTextures.clear();
    mBuffers.clear();
    mSamplers.clear();
    mPersistentResets.clear();
}

void ResourceBlackboard::SeedFromRenderTargets(const RenderTargets& targets, rhi::TextureHandle backbuffer) {
    auto pubTex = [&](const char* name, rhi::TextureHandle h) {
        if (h.IsValid()) mTextures[name] = h;
    };
    auto pubSamp = [&](const char* name, rhi::SamplerHandle s) {
        if (s.IsValid()) mSamplers[name] = s;
    };

    pubTex("SceneColor", targets.sceneColor);
    pubTex("Albedo", targets.albedo);
    pubTex("NormalRoughness", targets.normalRoughness);
    pubTex("MotionVectors", targets.motionVectors);
    pubTex("Depth", targets.depth);
    pubTex("AoBuffer", targets.aoBuffer);
    pubTex("ShadowMap", targets.shadowMap);
    pubTex("ReferenceColor", targets.referenceColor);
    pubTex("DummyBlack", targets.dummyBlack);
    pubTex("Backbuffer", backbuffer.IsValid() ? backbuffer : targets.backbufferCopy);

    pubSamp("LinearSampler", targets.linearSampler);
    pubSamp("NearestSampler", targets.nearestSampler);
    pubSamp("RepeatSampler", targets.repeatSampler);
    pubSamp("ShadowSampler", targets.shadowSampler);
}

void ResourceBlackboard::PublishTexture(const std::string& name, rhi::TextureHandle tex) {
    if (name.empty()) return;
    if (tex.IsValid()) {
        mTextures[name] = tex;
    } else {
        mTextures.erase(name);
    }
}

rhi::TextureHandle ResourceBlackboard::GetTexture(const std::string& name) const {
    auto it = mTextures.find(name);
    return (it != mTextures.end()) ? it->second : rhi::TextureHandle{};
}

bool ResourceBlackboard::HasTexture(const std::string& name) const {
    auto it = mTextures.find(name);
    return (it != mTextures.end()) && it->second.IsValid();
}

void ResourceBlackboard::PublishBuffer(const std::string& name, rhi::BufferHandle buf) {
    if (name.empty()) return;
    if (buf.IsValid()) {
        mBuffers[name] = buf;
    } else {
        mBuffers.erase(name);
    }
}

rhi::BufferHandle ResourceBlackboard::GetBuffer(const std::string& name) const {
    auto it = mBuffers.find(name);
    return (it != mBuffers.end()) ? it->second : rhi::BufferHandle{};
}

bool ResourceBlackboard::HasBuffer(const std::string& name) const {
    auto it = mBuffers.find(name);
    return (it != mBuffers.end()) && it->second.IsValid();
}

void ResourceBlackboard::PublishSampler(const std::string& name, rhi::SamplerHandle sampler) {
    if (name.empty()) return;
    if (sampler.IsValid()) {
        mSamplers[name] = sampler;
    } else {
        mSamplers.erase(name);
    }
}

rhi::SamplerHandle ResourceBlackboard::GetSampler(const std::string& name) const {
    auto it = mSamplers.find(name);
    return (it != mSamplers.end()) ? it->second : rhi::SamplerHandle{};
}

void ResourceBlackboard::MarkPersistentReset(const std::string& name) {
    if (!name.empty()) mPersistentResets.insert(name);
}

bool ResourceBlackboard::WasPersistentReset(const std::string& name) const {
    return mPersistentResets.find(name) != mPersistentResets.end();
}

} // namespace mnr
