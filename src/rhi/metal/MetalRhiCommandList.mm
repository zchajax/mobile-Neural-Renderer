#include "rhi/metal/MetalRhiInternal.h"
#include "core/Log.h"

#if defined(MNR_ENABLE_METAL)

#include <algorithm>
#include <cassert>
#include <cstring>

namespace mnr::rhi {

// ============================================================================
// MetalCommandList Implementation
// ============================================================================

void MetalCommandList::Reset(id<MTLCommandBuffer> cmdBuf, uint32_t frameIdx) {
    EndActiveEncoder();
    mCmdBuf = cmdBuf;
    mFrameIdx = frameIdx;
    mBoundGraphicsPipe = {};
    mBoundComputePipe = {};
    for (auto& cg : mBoundComputeGroups) {
        cg.group = {};
        cg.dynamicOffsets.clear();
    }
    mBoundIndexBuf = {};
    mBoundIndexOffset = 0;
    mPushConstSize = 0;
    mPushConstStages = ShaderStage::None;
    mPushConstDirty = false;
}

void MetalCommandList::EndActiveEncoder() {
    if (mRenderEnc) {
        [mRenderEnc endEncoding];
        mRenderEnc = nil;
    }
    if (mComputeEnc) {
        [mComputeEnc endEncoding];
        mComputeEnc = nil;
    }
    if (mBlitEnc) {
        [mBlitEnc endEncoding];
        mBlitEnc = nil;
    }
}

id<MTLComputeCommandEncoder> MetalCommandList::EnsureComputeEncoder() {
    if (mComputeEnc) return mComputeEnc;
    EndActiveEncoder();
    mComputeEnc = [mCmdBuf computeCommandEncoder];
    if (mComputeEnc && mBoundComputePipe.IsValid()) {
        if (auto* p = mDev.GetPipeline(mBoundComputePipe)) {
            if (p->isCompute && p->computePipe) {
                [mComputeEnc setComputePipelineState:p->computePipe];
            }
        }
        for (uint32_t s = 0; s < mBoundComputeGroups.size(); ++s) {
            const auto& cg = mBoundComputeGroups[s];
            if (cg.group.IsValid()) {
                ApplyComputeBindGroup(s, cg.group,
                                      cg.dynamicOffsets.empty() ? nullptr : cg.dynamicOffsets.data(),
                                      static_cast<uint32_t>(cg.dynamicOffsets.size()));
            }
        }
    }
    return mComputeEnc;
}

id<MTLBlitCommandEncoder> MetalCommandList::EnsureBlitEncoder() {
    if (mBlitEnc) return mBlitEnc;
    EndActiveEncoder();
    mBlitEnc = [mCmdBuf blitCommandEncoder];
    return mBlitEnc;
}

void MetalCommandList::TransitionTexture(TextureHandle tex, ResourceState newState) {
    if (newState == ResourceState::Undefined) return;
    if (auto* t = mDev.GetTexture(tex)) {
        t->state = newState;
    }
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeTextures];
    }
}

void MetalCommandList::BufferBarrier(BufferHandle /*buf*/, BufferBarrierKind /*kind*/) {
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void MetalCommandList::TransitionBatch(const TextureBarrierDesc* texBarriers, uint32_t texCount,
                                       const BufferBarrierDesc* bufBarriers, uint32_t bufCount) {
    if (!texBarriers) texCount = 0;
    if (!bufBarriers) bufCount = 0;
    if (texCount == 0 && bufCount == 0) return;

    if (mRenderEnc) {
        MNR_LOG_ERROR("MetalCommandList::TransitionBatch called inside an active render pass; ignored.");
        return;
    }

    MTLBarrierScope scope = 0;
    for (uint32_t i = 0; i < texCount; ++i) {
        if (texBarriers[i].newState == ResourceState::Undefined) continue;
        if (auto* t = mDev.GetTexture(texBarriers[i].texture)) {
            t->state = texBarriers[i].newState;
            scope |= MTLBarrierScopeTextures;
        }
    }
    if (bufCount > 0) {
        scope |= MTLBarrierScopeBuffers;
    }
    if (mComputeEnc && scope != 0) {
        [mComputeEnc memoryBarrierWithScope:scope];
    }
}

void MetalCommandList::TransitionBufferForExternalRuntime(BufferHandle buf, bool /*gpuWrote*/) {
    // Metal IOSurface MTLBuffer shares unified Apple Silicon memory directly with CoreML ANE
    if (auto* b = mDev.GetBuffer(buf)) {
        b->ownedByExternalRuntime = true;
    }
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void MetalCommandList::TransitionBufferForGpu(BufferHandle buf, bool /*hostWrote*/) {
    if (auto* b = mDev.GetBuffer(buf)) {
        b->ownedByExternalRuntime = false;
    }
    if (mComputeEnc) {
        [mComputeEnc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

void MetalCommandList::BeginRenderPass(const RenderPassBeginDesc& desc) {
    EndActiveEncoder();
    if (!mCmdBuf) return;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];

    mActiveRenderExtent = {std::max(1u, desc.extent.width), std::max(1u, desc.extent.height)};
    bool capturedExtent = false;

    for (size_t i = 0; i < desc.colorAttachments.size(); ++i) {
        const auto& ca = desc.colorAttachments[i];
        id<MTLTexture> tex = nil;
        if (ca.textureView.IsValid()) {
            if (auto* v = mDev.GetTextureView(ca.textureView)) {
                tex = v->view;
                if (auto* pt = mDev.GetTexture(v->parentTex)) pt->state = ca.finalState;
            }
        } else if (auto* t = mDev.GetTexture(ca.texture)) {
            tex = t->defaultView ? t->defaultView : t->texture;
            t->state = ca.finalState;
        }
        if (!tex) continue;
        if (!capturedExtent) {
            mActiveRenderExtent = {static_cast<uint32_t>(tex.width), static_cast<uint32_t>(tex.height)};
            capturedExtent = true;
        }
        MTLRenderPassColorAttachmentDescriptor* att = rpd.colorAttachments[i];
        att.texture = tex;
        att.loadAction = ToMtlLoadOp(ca.loadOp);
        att.storeAction = ToMtlStoreOp(ca.storeOp);
        att.clearColor = MTLClearColorMake(ca.clearColor.r, ca.clearColor.g, ca.clearColor.b, ca.clearColor.a);
    }

    if (desc.hasDepth) {
        const auto& da = desc.depthAttachment;
        LoadOp depthLoadOp = da.loadOp;
        StoreOp depthStoreOp = da.storeOp;
        if (da.readOnly && depthLoadOp == LoadOp::Clear) {
            MNR_LOG_ERROR("MetalCommandList::BeginRenderPass: illegal read-only depth attachment with LoadOp::Clear; coercing to LoadOp::Load.");
            assert(false && "Read-only depth attachment cannot use LoadOp::Clear");
            depthLoadOp = LoadOp::Load;
        }
        id<MTLTexture> dTex = nil;
        if (da.textureView.IsValid()) {
            if (auto* v = mDev.GetTextureView(da.textureView)) {
                dTex = v->view;
                if (auto* pt = mDev.GetTexture(v->parentTex)) pt->state = da.finalState;
            }
        } else if (auto* t = mDev.GetTexture(da.texture)) {
            dTex = t->defaultView ? t->defaultView : t->texture;
            t->state = da.finalState;
        }
        if (dTex) {
            if (!capturedExtent) {
                mActiveRenderExtent = {static_cast<uint32_t>(dTex.width), static_cast<uint32_t>(dTex.height)};
                capturedExtent = true;
            }
            rpd.depthAttachment.texture = dTex;
            rpd.depthAttachment.loadAction = ToMtlLoadOp(depthLoadOp);
            rpd.depthAttachment.storeAction = ToMtlStoreOp(depthStoreOp);
            rpd.depthAttachment.clearDepth = static_cast<double>(da.clearDepth);
        }
    }

    mRenderEnc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    if (desc.debugName && mRenderEnc) {
        mRenderEnc.label = [NSString stringWithUTF8String:desc.debugName];
    }
    mBoundGraphicsPipe = {};
    mBoundComputePipe = {};
    for (auto& cg : mBoundComputeGroups) {
        cg.group = {};
        cg.dynamicOffsets.clear();
    }
    mPushConstDirty = false;
}

void MetalCommandList::EndRenderPass() {
    if (mRenderEnc) {
        [mRenderEnc endEncoding];
        mRenderEnc = nil;
    }
    mBoundGraphicsPipe = {};
}

void MetalCommandList::SetViewport(const Viewport& vp) {
    if (!mRenderEnc) return;
    MTLViewport mvp{};
    mvp.originX = vp.x;
    mvp.originY = vp.y;
    mvp.width = std::max(1.0, static_cast<double>(vp.width));
    mvp.height = std::max(1.0, static_cast<double>(vp.height));
    mvp.znear = vp.minDepth;
    mvp.zfar = vp.maxDepth;
    [mRenderEnc setViewport:mvp];
}

void MetalCommandList::SetScissor(const Rect2D& scissor) {
    if (!mRenderEnc) return;
    const NSUInteger maxW = std::max<NSUInteger>(1, mActiveRenderExtent.width);
    const NSUInteger maxH = std::max<NSUInteger>(1, mActiveRenderExtent.height);
    const NSUInteger x = std::min<NSUInteger>(static_cast<NSUInteger>(std::max(0, scissor.offset.x)), maxW - 1);
    const NSUInteger y = std::min<NSUInteger>(static_cast<NSUInteger>(std::max(0, scissor.offset.y)), maxH - 1);
    const NSUInteger w = std::min<NSUInteger>(std::max<NSUInteger>(1, scissor.extent.width), maxW - x);
    const NSUInteger h = std::min<NSUInteger>(std::max<NSUInteger>(1, scissor.extent.height), maxH - y);
    MTLScissorRect sr{x, y, w, h};
    [mRenderEnc setScissorRect:sr];
}

void MetalCommandList::BindGraphicsPipeline(PipelineHandle pipeline) {
    auto* p = mDev.GetPipeline(pipeline);
    if (!mRenderEnc || !p || p->isCompute || !p->renderPipe) {
        mBoundGraphicsPipe = {};
        MNR_LOG_ERROR("MetalCommandList::BindGraphicsPipeline: invalid pipeline handle (id=%llu); subsequent draws skipped.",
                      static_cast<unsigned long long>(pipeline.id));
        return;
    }
    mBoundGraphicsPipe = pipeline;
    [mRenderEnc setRenderPipelineState:p->renderPipe];
    if (p->depthStencil) {
        [mRenderEnc setDepthStencilState:p->depthStencil];
    }
    [mRenderEnc setCullMode:ToMtlCullMode(p->cullMode)];
    [mRenderEnc setFrontFacingWinding:ToMtlWinding(p->frontFace)];
}

void MetalCommandList::BindComputePipeline(PipelineHandle pipeline) {
    auto* p = mDev.GetPipeline(pipeline);
    if (!p || !p->isCompute || !p->computePipe) {
        mBoundComputePipe = {};
        MNR_LOG_ERROR("MetalCommandList::BindComputePipeline: invalid pipeline handle (id=%llu); subsequent dispatches skipped.",
                      static_cast<unsigned long long>(pipeline.id));
        return;
    }
    mBoundComputePipe = pipeline;
    auto enc = EnsureComputeEncoder();
    if (enc) {
        [enc setComputePipelineState:p->computePipe];
    }
}

MTLSize MetalCommandList::ActiveComputeThreadgroupSize() const {
    if (auto* p = mDev.GetPipeline(mBoundComputePipe)) {
        return p->threadsPerThreadgroup;
    }
    return MTLSizeMake(8, 8, 1);
}

id<MTLBuffer> MetalCommandList::ResolveArgBuffer(BindGroupHandle group,
                                                 const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount,
                                                 uint64_t& outOffset) {
    outOffset = 0;
    auto* g = mDev.GetBindGroup(group);
    if (!g || !g->argBuffer) return nil;
    auto* layout = mDev.GetBindGroupLayout(g->layout);
    if (!layout || !dynamicOffsets || dynamicOffsetCount == 0 || !layout->argEncoder || layout->encodedLength == 0) {
        return g->argBuffer;
    }
    uint64_t sliceOff = 0;
    id<MTLBuffer> ringBuf = mDev.AllocDynamicArgSlice(mFrameIdx, layout->encodedLength, sliceOff);
    if (!ringBuf) return g->argBuffer;

    std::memcpy(static_cast<uint8_t*>([ringBuf contents]) + sliceOff,
                [g->argBuffer contents],
                static_cast<size_t>(layout->encodedLength));
    [layout->argEncoder setArgumentBuffer:ringBuf offset:sliceOff];
    const uint32_t count = std::min<uint32_t>(
        dynamicOffsetCount, static_cast<uint32_t>(layout->dynamicUboBindings.size()));
    for (uint32_t dynIdx = 0; dynIdx < count; ++dynIdx) {
        const uint32_t binding = layout->dynamicUboBindings[dynIdx];
        for (const auto& r : g->resources) {
            if (r.binding == binding) {
                id<MTLBuffer> liveBuf = mDev.ResolveBoundBuffer(r);
                if (liveBuf) {
                    [layout->argEncoder setBuffer:liveBuf
                                           offset:r.bufferOffset + dynamicOffsets[dynIdx]
                                          atIndex:r.binding];
                }
                break;
            }
        }
    }
    outOffset = sliceOff;
    return ringBuf;
}

void MetalCommandList::ApplyComputeBindGroup(uint32_t setIndex, BindGroupHandle group,
                                             const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) {
    if (!mComputeEnc || !mBoundComputePipe.IsValid()) return;
    auto* g = mDev.GetBindGroup(group);
    if (!g || !g->argBuffer) return;

    uint64_t boundArgOff = 0;
    id<MTLBuffer> boundArgBuf = ResolveArgBuffer(group, dynamicOffsets, dynamicOffsetCount, boundArgOff);
    if (!boundArgBuf) return;

    [mComputeEnc setBuffer:boundArgBuf offset:boundArgOff atIndex:setIndex];
    for (const auto& r : g->resources) {
        id<MTLResource> liveRes = mDev.ResolveBoundResource(r);
        if (!liveRes) continue;
        MTLResourceUsage usage = r.writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        [mComputeEnc useResource:liveRes usage:usage];
    }
}

void MetalCommandList::BindGroup(uint32_t setIndex, BindGroupHandle group,
                                 const uint32_t* dynamicOffsets, uint32_t dynamicOffsetCount) {
    const PipelineHandle activePipe = mRenderEnc ? mBoundGraphicsPipe : mBoundComputePipe;
    auto* p = mDev.GetPipeline(activePipe);
    auto* g = mDev.GetBindGroup(group);
    if (!p || !g || !g->argBuffer) return;
    auto* layoutSlot = mDev.GetBindGroupLayout(g->layout);
    if (!layoutSlot) return;

#if !defined(NDEBUG)
    if (setIndex >= p->layouts.size() || p->layouts[setIndex] != g->layout) {
        MNR_LOG_ERROR("MetalCommandList::BindGroup: BindGroup layout mismatch at set %u (group layout=%llu, pipe expects=%llu)",
                      setIndex,
                      static_cast<unsigned long long>(g->layout.id),
                      static_cast<unsigned long long>(setIndex < p->layouts.size() ? p->layouts[setIndex].id : 0ull));
        assert(false && "BindGroup layout does not match bound pipeline layout");
        return;
    }
#endif

    if (!mRenderEnc) {
        if (setIndex < mBoundComputeGroups.size()) {
            mBoundComputeGroups[setIndex].group = group;
            if (dynamicOffsets && dynamicOffsetCount > 0) {
                mBoundComputeGroups[setIndex].dynamicOffsets.assign(dynamicOffsets, dynamicOffsets + dynamicOffsetCount);
            } else {
                mBoundComputeGroups[setIndex].dynamicOffsets.clear();
            }
        }
        const bool hadEnc = (mComputeEnc != nil);
        EnsureComputeEncoder();
        if (hadEnc) {
            ApplyComputeBindGroup(setIndex, group, dynamicOffsets, dynamicOffsetCount);
        }
        return;
    }

    uint64_t boundArgOff = 0;
    id<MTLBuffer> boundArgBuf = ResolveArgBuffer(group, dynamicOffsets, dynamicOffsetCount, boundArgOff);
    if (!boundArgBuf) return;

    bool usedVert = false;
    bool usedFrag = false;
    for (const auto& e : layoutSlot->desc.entries) {
        if (HasFlag(e.stages, ShaderStage::Vertex)) usedVert = true;
        if (HasFlag(e.stages, ShaderStage::Fragment)) usedFrag = true;
    }
    if (usedVert) [mRenderEnc setVertexBuffer:boundArgBuf offset:boundArgOff atIndex:setIndex];
    if (usedFrag) [mRenderEnc setFragmentBuffer:boundArgBuf offset:boundArgOff atIndex:setIndex];

    for (const auto& r : g->resources) {
        id<MTLResource> liveRes = mDev.ResolveBoundResource(r);
        if (!liveRes) continue;
        MTLResourceUsage usage = r.writable ? (MTLResourceUsageRead | MTLResourceUsageWrite) : MTLResourceUsageRead;
        MTLRenderStages stages = 0;
        if (HasFlag(r.stages, ShaderStage::Vertex)) stages |= MTLRenderStageVertex;
        if (HasFlag(r.stages, ShaderStage::Fragment)) stages |= MTLRenderStageFragment;
        if (stages == 0) stages = MTLRenderStageVertex | MTLRenderStageFragment;
        [mRenderEnc useResource:liveRes usage:usage stages:stages];
    }
}

void MetalCommandList::PushConstants(ShaderStage stages, uint32_t offset, uint32_t size, const void* data) {
    if (!data || size == 0 || offset + size > sizeof(mPushConstBuf)) return;
    if (offset == 0) {
        mPushConstSize = 0;
        mPushConstStages = ShaderStage::None;
    }
    std::memcpy(mPushConstBuf + offset, data, size);
    mPushConstSize = std::max(mPushConstSize, offset + size);
    mPushConstStages = mPushConstStages | stages;
    mPushConstDirty = true;
    FlushPendingPushConstants();
}

void MetalCommandList::FlushPendingPushConstants() {
    if (!mPushConstDirty || mPushConstSize == 0) return;
    if (mRenderEnc) {
        if (HasFlag(mPushConstStages, ShaderStage::Vertex)) {
            [mRenderEnc setVertexBytes:mPushConstBuf length:mPushConstSize atIndex:kMetalPushConstantBufferIndex];
        }
        if (HasFlag(mPushConstStages, ShaderStage::Fragment)) {
            [mRenderEnc setFragmentBytes:mPushConstBuf length:mPushConstSize atIndex:kMetalPushConstantBufferIndex];
        }
        mPushConstDirty = false;
    } else if (mComputeEnc) {
        [mComputeEnc setBytes:mPushConstBuf length:mPushConstSize atIndex:kMetalPushConstantBufferIndex];
        mPushConstDirty = false;
    }
}

void MetalCommandList::BindVertexBuffer(uint32_t slot, BufferHandle buffer, uint64_t offset) {
    auto* b = mDev.GetBuffer(buffer);
    if (!mRenderEnc || !b || !b->buffer) return;
    [mRenderEnc setVertexBuffer:b->buffer offset:offset atIndex:MetalVertexBufferIndex(slot)];
}

void MetalCommandList::BindIndexBuffer(BufferHandle buffer, uint64_t offset, IndexType indexType) {
    mBoundIndexBuf = buffer;
    mBoundIndexOffset = offset;
    mBoundIndexType = indexType;
}

void MetalCommandList::Draw(uint32_t vertexCount, uint32_t instanceCount,
                            uint32_t firstVertex, uint32_t firstInstance) {
    if (!mRenderEnc || !mBoundGraphicsPipe.IsValid()) return;
    FlushPendingPushConstants();
    [mRenderEnc drawPrimitives:MTLPrimitiveTypeTriangle
                   vertexStart:firstVertex
                   vertexCount:vertexCount
                 instanceCount:instanceCount
                  baseInstance:firstInstance];
}

void MetalCommandList::DrawIndexed(uint32_t indexCount, uint32_t instanceCount,
                                   uint32_t firstIndex, int32_t vertexOffset, uint32_t firstInstance) {
    auto* ib = mDev.GetBuffer(mBoundIndexBuf);
    if (!mRenderEnc || !mBoundGraphicsPipe.IsValid() || !ib || !ib->buffer) return;
    FlushPendingPushConstants();
    const MTLIndexType mtlIdxType = (mBoundIndexType == IndexType::Uint16) ? MTLIndexTypeUInt16 : MTLIndexTypeUInt32;
    const uint64_t elemBytes = (mBoundIndexType == IndexType::Uint16) ? 2ull : 4ull;
    [mRenderEnc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                           indexCount:indexCount
                            indexType:mtlIdxType
                          indexBuffer:ib->buffer
                    indexBufferOffset:mBoundIndexOffset + static_cast<uint64_t>(firstIndex) * elemBytes
                        instanceCount:instanceCount
                           baseVertex:vertexOffset
                         baseInstance:firstInstance];
}

void MetalCommandList::Dispatch(uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ) {
    if (!mBoundComputePipe.IsValid() || groupCountX == 0 || groupCountY == 0 || groupCountZ == 0) return;
    auto enc = EnsureComputeEncoder();
    if (!enc) return;
    FlushPendingPushConstants();
    [enc dispatchThreadgroups:MTLSizeMake(groupCountX, groupCountY, groupCountZ)
        threadsPerThreadgroup:ActiveComputeThreadgroupSize()];
}

void MetalCommandList::DispatchIndirect(BufferHandle indirectBuffer, uint64_t offset) {
    if (!mBoundComputePipe.IsValid()) return;
    auto* b = mDev.GetBuffer(indirectBuffer);
    if (!b || !b->buffer) return;
    auto enc = EnsureComputeEncoder();
    if (!enc) return;
    FlushPendingPushConstants();
    [enc dispatchThreadgroupsWithIndirectBuffer:b->buffer
                           indirectBufferOffset:offset
                          threadsPerThreadgroup:ActiveComputeThreadgroupSize()];
}

void MetalCommandList::ClearColorTexture(TextureHandle tex, const glm::vec4& color) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->texture) return;
    EndActiveEncoder();
    id<MTLTexture> target = t->defaultView ? t->defaultView : t->texture;
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = target;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(color.r, color.g, color.b, color.a);
    id<MTLRenderCommandEncoder> enc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    [enc endEncoding];
    t->state = ResourceState::ColorAttachment;
}

void MetalCommandList::ClearDepthTexture(TextureHandle tex, float depth) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->texture) return;
    EndActiveEncoder();
    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.depthAttachment.texture = t->texture;
    rpd.depthAttachment.loadAction = MTLLoadActionClear;
    rpd.depthAttachment.storeAction = MTLStoreActionStore;
    rpd.depthAttachment.clearDepth = static_cast<double>(depth);
    id<MTLRenderCommandEncoder> enc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    [enc endEncoding];
    t->state = ResourceState::DepthWrite;
}

void MetalCommandList::FillBuffer(BufferHandle buf, uint64_t offset, uint64_t size, uint32_t value) {
    auto* b = mDev.GetBuffer(buf);
    if (!b || !b->buffer || offset >= b->size) return;
    const uint64_t fillBytes = (size == 0) ? (b->size - offset) : std::min(size, b->size - offset);
    if (fillBytes == 0) return;

    auto blit = EnsureBlitEncoder();
    const uint8_t b0 = static_cast<uint8_t>(value & 0xFFu);
    const uint32_t uniformPattern = static_cast<uint32_t>(b0) * 0x01010101u;
    if (value == uniformPattern) {
        [blit fillBuffer:b->buffer range:NSMakeRange(offset, fillBytes) value:b0];
    } else {
        std::vector<uint32_t> tmp(static_cast<size_t>((fillBytes + 3ull) / 4ull), value);
        id<MTLBuffer> stage = [mDev.mDevice newBufferWithBytes:tmp.data()
                                                        length:fillBytes
                                                       options:MTLResourceStorageModeShared];
        [blit copyFromBuffer:stage sourceOffset:0 toBuffer:b->buffer destinationOffset:offset size:fillBytes];
    }
}

void MetalCommandList::UpdateBufferInline(BufferHandle buf, uint64_t offset, uint64_t size, const void* data) {
    auto* b = mDev.GetBuffer(buf);
    if (!b || !b->buffer || !data || size == 0 || offset + size > b->size) return;
    auto blit = EnsureBlitEncoder();
    id<MTLBuffer> stage = [mDev.mDevice newBufferWithBytes:data
                                                    length:size
                                                   options:MTLResourceStorageModeShared];
    [blit copyFromBuffer:stage sourceOffset:0 toBuffer:b->buffer destinationOffset:offset size:size];
}

void MetalCommandList::CopyTexture(TextureHandle src, TextureHandle dst, Extent2D extent) {
    auto* s = mDev.GetTexture(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d || !s->texture || !d->texture) return;
    auto blit = EnsureBlitEncoder();
    const uint32_t w = std::min({extent.width, s->desc.width, d->desc.width});
    const uint32_t h = std::min({extent.height, s->desc.height, d->desc.height});
    [blit copyFromTexture:s->texture
              sourceSlice:0
              sourceLevel:0
             sourceOrigin:MTLOriginMake(0, 0, 0)
               sourceSize:MTLSizeMake(std::max(1u, w), std::max(1u, h), 1)
                toTexture:d->texture
         destinationSlice:0
         destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    d->state = ResourceState::TransferDst;
}

void MetalCommandList::CopyBuffer(BufferHandle src, BufferHandle dst, uint64_t size,
                                  uint64_t srcOffset, uint64_t dstOffset) {
    auto* s = mDev.GetBuffer(src);
    auto* d = mDev.GetBuffer(dst);
    if (!s || !d || !s->buffer || !d->buffer || size == 0) return;
    auto blit = EnsureBlitEncoder();
    [blit copyFromBuffer:s->buffer
            sourceOffset:srcOffset
                toBuffer:d->buffer
       destinationOffset:dstOffset
                    size:size];
}

void MetalCommandList::CopyBufferToTexture(BufferHandle src, TextureHandle dst,
                                           uint32_t width, uint32_t height,
                                           uint32_t mipLevel, uint32_t arrayLayer,
                                           uint64_t bufferOffset) {
    auto* s = mDev.GetBuffer(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d || !s->buffer || !d->texture) return;
    uint32_t bpr = 0, bpi = 0;
    GetMetalFormatLayoutMetrics(d->desc.format, width, height, bpr, bpi);
    auto blit = EnsureBlitEncoder();
    [blit copyFromBuffer:s->buffer
            sourceOffset:bufferOffset
       sourceBytesPerRow:bpr
     sourceBytesPerImage:bpi
              sourceSize:MTLSizeMake(std::max(1u, width), std::max(1u, height), 1)
               toTexture:d->texture
        destinationSlice:arrayLayer
        destinationLevel:mipLevel
       destinationOrigin:MTLOriginMake(0, 0, 0)];
    d->state = ResourceState::TransferDst;
}

void MetalCommandList::BlitTexture(TextureHandle src, uint32_t srcMip, uint32_t srcLayer, Extent2D srcExtent,
                                   TextureHandle dst, uint32_t dstMip, uint32_t dstLayer, Extent2D dstExtent,
                                   Filter filter) {
    auto* s = mDev.GetTexture(src);
    auto* d = mDev.GetTexture(dst);
    if (!s || !d || !s->texture || !d->texture) return;

    if (srcExtent == dstExtent && s->desc.format == d->desc.format) {
        auto blit = EnsureBlitEncoder();
        [blit copyFromTexture:s->texture
                  sourceSlice:srcLayer
                  sourceLevel:srcMip
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(std::max(1u, srcExtent.width), std::max(1u, srcExtent.height), 1)
                    toTexture:d->texture
             destinationSlice:dstLayer
             destinationLevel:dstMip
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        return;
    }

    EndActiveEncoder();
    id<MTLTexture> srcTex = s->defaultView ? s->defaultView : s->texture;
    id<MTLTexture> srcView = [srcTex newTextureViewWithPixelFormat:srcTex.pixelFormat
                                                       textureType:MTLTextureType2D
                                                            levels:NSMakeRange(srcMip, 1)
                                                            slices:NSMakeRange(srcLayer, 1)];
    id<MTLTexture> dstTex = d->defaultView ? d->defaultView : d->texture;
    id<MTLRenderPipelineState> pipe = mDev.GetOrCreateBlitPipeline(dstTex.pixelFormat);
    if (!srcView || !pipe) return;

    MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = dstTex;
    rpd.colorAttachments[0].level = dstMip;
    rpd.colorAttachments[0].slice = dstLayer;
    rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLRenderCommandEncoder> enc = [mCmdBuf renderCommandEncoderWithDescriptor:rpd];
    [enc setRenderPipelineState:pipe];
    [enc setViewport:{0.0, 0.0, static_cast<double>(dstExtent.width), static_cast<double>(dstExtent.height), 0.0, 1.0}];
    [enc setFragmentTexture:srcView atIndex:0];
    [enc setFragmentSamplerState:(filter == Filter::Nearest ? mDev.mBlitNearestSampler : mDev.mBlitLinearSampler) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [enc endEncoding];
}

void MetalCommandList::GenerateMipmaps(TextureHandle tex) {
    auto* t = mDev.GetTexture(tex);
    if (!t || !t->texture) return;
    if (t->desc.mipLevels <= 1) {
        TransitionTexture(tex, ResourceState::ShaderRead);
        return;
    }
    id<MTLTexture> target = t->defaultView ? t->defaultView : t->texture;
    auto blit = EnsureBlitEncoder();
    [blit generateMipmapsForTexture:target];
    t->state = ResourceState::ShaderRead;
}

void MetalCommandList::BeginDebugLabel(const char* label, const glm::vec4& /*color*/) {
    if (!label || !mCmdBuf) return;
    [mCmdBuf pushDebugGroup:[NSString stringWithUTF8String:label]];
}

void MetalCommandList::EndDebugLabel() {
    if (!mCmdBuf) return;
    [mCmdBuf popDebugGroup];
}

void MetalCommandList::ResetTimestamps(uint32_t frameIndex, uint64_t frameNumber) {
    const uint32_t fi = frameIndex % kMetalMaxFramesInFlight;
    mDev.mFrameScopes[fi].clear();
    mDev.mFrameScopeDepth[fi] = 0;
    mDev.mFrameTimestampNumber[fi] = frameNumber;
    mDev.mFrameRecorded[fi] = true;
}

uint32_t MetalCommandList::BeginTimestampScope(uint32_t frameIndex, const std::string& name) {
    const uint32_t fi = frameIndex % kMetalMaxFramesInFlight;
    if (mDev.mFrameScopes[fi].size() >= kMetalMaxTimestampScopes) return UINT32_MAX;
    const uint32_t id = static_cast<uint32_t>(mDev.mFrameScopes[fi].size());
    const uint32_t startIdx = id * 2u;
    const bool nested = mDev.mFrameScopeDepth[fi] > 0;
    ++mDev.mFrameScopeDepth[fi];
    mDev.mFrameScopes[fi].push_back({name, startIdx, startIdx + 1u, nested});
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mDev.mSupportsBlitCounterSampling && mDev.mTimestampBufs[fi]) {
            auto blit = EnsureBlitEncoder();
            [blit sampleCountersInBuffer:mDev.mTimestampBufs[fi] atSampleIndex:startIdx withBarrier:YES];
        }
    }
    return id;
}

void MetalCommandList::EndTimestampScope(uint32_t frameIndex, uint32_t scopeId) {
    const uint32_t fi = frameIndex % kMetalMaxFramesInFlight;
    if (scopeId >= mDev.mFrameScopes[fi].size()) return;
    if (mDev.mFrameScopeDepth[fi] > 0) --mDev.mFrameScopeDepth[fi];
    if (@available(iOS 14.0, macOS 11.0, *)) {
        if (mDev.mSupportsBlitCounterSampling && mDev.mTimestampBufs[fi]) {
            auto blit = EnsureBlitEncoder();
            [blit sampleCountersInBuffer:mDev.mTimestampBufs[fi]
                           atSampleIndex:mDev.mFrameScopes[fi][scopeId].endIdx
                             withBarrier:YES];
        }
    }
}

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
