#include "rhi/vulkan/VulkanRhiInternal.h"
#include "rhi/VulkanPipeline.h"
#include "core/Log.h"

#include <algorithm>
#include <array>
#include <iterator>

namespace mnr::rhi {

namespace {

inline size_t HashCombine(size_t h, size_t v) {
    return h ^ (v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2));
}

} // namespace

// ============================================================================
// RenderPass & Framebuffer Cache Keys
// ============================================================================

bool VulkanRhiDevice::RenderPassKey::operator==(const RenderPassKey& o) const {
    if (colorCount != o.colorCount || hasDepth != o.hasDepth) return false;
    for (uint32_t i = 0; i < colorCount; ++i) {
        if (colorFormats[i] != o.colorFormats[i] || colorLoads[i] != o.colorLoads[i] ||
            colorStores[i] != o.colorStores[i] || colorInitLayouts[i] != o.colorInitLayouts[i] ||
            colorFinalLayouts[i] != o.colorFinalLayouts[i]) {
            return false;
        }
    }
    if (hasDepth) {
        if (depthFormat != o.depthFormat || depthLoad != o.depthLoad || depthStore != o.depthStore ||
            depthInitLayout != o.depthInitLayout || depthFinalLayout != o.depthFinalLayout ||
            depthReadOnly != o.depthReadOnly) {
            return false;
        }
    }
    return true;
}

size_t VulkanRhiDevice::RenderPassKeyHash::operator()(const RenderPassKey& k) const {
    size_t h = HashCombine(0, k.colorCount);
    for (uint32_t i = 0; i < k.colorCount; ++i) {
        h = HashCombine(h, static_cast<size_t>(k.colorFormats[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorLoads[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorStores[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorInitLayouts[i]));
        h = HashCombine(h, static_cast<size_t>(k.colorFinalLayouts[i]));
    }
    h = HashCombine(h, k.hasDepth ? 1 : 0);
    if (k.hasDepth) {
        h = HashCombine(h, static_cast<size_t>(k.depthFormat));
        h = HashCombine(h, static_cast<size_t>(k.depthLoad));
        h = HashCombine(h, static_cast<size_t>(k.depthStore));
        h = HashCombine(h, static_cast<size_t>(k.depthInitLayout));
        h = HashCombine(h, static_cast<size_t>(k.depthFinalLayout));
        h = HashCombine(h, k.depthReadOnly ? 1 : 0);
    }
    return h;
}

bool VulkanRhiDevice::FramebufferKey::operator==(const FramebufferKey& o) const {
    if (rp != o.rp || width != o.width || height != o.height || viewCount != o.viewCount) return false;
    for (uint32_t i = 0; i < viewCount; ++i) {
        if (views[i] != o.views[i]) return false;
    }
    return true;
}

size_t VulkanRhiDevice::FramebufferKeyHash::operator()(const FramebufferKey& k) const {
    size_t h = HashCombine(0, reinterpret_cast<size_t>(k.rp));
    h = HashCombine(h, k.width);
    h = HashCombine(h, k.height);
    h = HashCombine(h, k.viewCount);
    for (uint32_t i = 0; i < k.viewCount; ++i) {
        h = HashCombine(h, reinterpret_cast<size_t>(k.views[i]));
    }
    return h;
}

// ============================================================================
// BindGroupLayouts & BindGroups (Descriptor Sets)
// ============================================================================

BindGroupLayoutHandle VulkanRhiDevice::CreateBindGroupLayout(const BindGroupLayoutDesc& desc) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.reserve(desc.entries.size());
    for (const auto& e : desc.entries) {
        VkDescriptorSetLayoutBinding b{};
        b.binding = e.binding;
        b.descriptorType = ToVkDescriptorType(e.type);
        b.descriptorCount = std::max(e.count, 1u);
        b.stageFlags = ToVkShaderStages(e.stages);
        bindings.push_back(b);
    }

    VkDescriptorSetLayoutCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    ci.bindingCount = static_cast<uint32_t>(bindings.size());
    ci.pBindings = bindings.data();

    VkDescriptorSetLayout layout = VK_NULL_HANDLE;
    VkResult rc = vkCreateDescriptorSetLayout(mCtx.GetDevice(), &ci, nullptr, &layout);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::CreateBindGroupLayout('%s'): vkCreateDescriptorSetLayout failed (%s)",
                      desc.debugName ? desc.debugName : "?", VkResultToString(rc));
        return {};
    }
    if (desc.debugName) {
        mCtx.SetObjectName(VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT, reinterpret_cast<uint64_t>(layout), desc.debugName);
    }
    return mBindGroupLayouts.Allocate(BindGroupLayoutSlot{layout}, desc.debugName);
}

void VulkanRhiDevice::DestroyBindGroupLayout(BindGroupLayoutHandle& layout) {
    if (auto* l = GetBindGroupLayout(layout)) {
        if (l->layout) vkDestroyDescriptorSetLayout(mCtx.GetDevice(), l->layout, nullptr);
    }
    mBindGroupLayouts.Release(layout);
    layout = {};
}

VkDescriptorPool VulkanRhiDevice::AllocateDescriptorPoolChunk() {
    VkDescriptorPoolSize poolSizes[] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,         256},
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,  64},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         512},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,         2048},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          256},
        {VK_DESCRIPTOR_TYPE_SAMPLER,                512},
    };
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 256;
    dpci.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
    dpci.pPoolSizes = poolSizes;

    VkDescriptorPool pool = VK_NULL_HANDLE;
    VkResult rc = vkCreateDescriptorPool(mCtx.GetDevice(), &dpci, nullptr, &pool);
    if (rc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::AllocateDescriptorPoolChunk: vkCreateDescriptorPool failed (%s)",
                      VkResultToString(rc));
        return VK_NULL_HANDLE;
    }
    mDescriptorPools.push_back(pool);
    return pool;
}

BindGroupHandle VulkanRhiDevice::CreateBindGroup(const BindGroupDesc& desc) {
    auto* layoutSlot = GetBindGroupLayout(desc.layout);
    if (!layoutSlot) return {};

    if (mDescriptorPools.empty() && AllocateDescriptorPoolChunk() == VK_NULL_HANDLE) {
        return {};
    }

    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorPool ownerPool = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &layoutSlot->layout;

    VkResult rc = VK_ERROR_OUT_OF_POOL_MEMORY;
    for (auto it = mDescriptorPools.rbegin(); it != mDescriptorPools.rend(); ++it) {
        dsai.descriptorPool = *it;
        rc = vkAllocateDescriptorSets(mCtx.GetDevice(), &dsai, &set);
        if (rc == VK_SUCCESS) {
            ownerPool = *it;
            break;
        }
        if (rc != VK_ERROR_OUT_OF_POOL_MEMORY && rc != VK_ERROR_FRAGMENTED_POOL) {
            MNR_LOG_ERROR("VulkanRhiDevice::CreateBindGroup('%s'): vkAllocateDescriptorSets failed (%s)",
                          desc.debugName ? desc.debugName : "?", VkResultToString(rc));
            return {};
        }
    }
    if (rc != VK_SUCCESS) {
        ownerPool = AllocateDescriptorPoolChunk();
        if (ownerPool == VK_NULL_HANDLE) return {};
        dsai.descriptorPool = ownerPool;
        rc = vkAllocateDescriptorSets(mCtx.GetDevice(), &dsai, &set);
        if (rc != VK_SUCCESS) {
            MNR_LOG_ERROR("VulkanRhiDevice::CreateBindGroup('%s'): vkAllocateDescriptorSets failed on new chunk (%s)",
                          desc.debugName ? desc.debugName : "?", VkResultToString(rc));
            return {};
        }
    }

    BindGroupHandle handle = mBindGroups.Allocate(BindGroupSlot{set, ownerPool, desc.layout}, desc.debugName);
    if (!desc.entries.empty()) {
        UpdateBindGroup(handle, desc.entries);
    }
    return handle;
}

void VulkanRhiDevice::UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) {
    auto* g = GetBindGroup(group);
    if (!g || entries.empty()) return;

    std::vector<VkDescriptorBufferInfo> bufInfos;
    std::vector<VkDescriptorImageInfo> imgInfos;
    bufInfos.reserve(entries.size());
    imgInfos.reserve(entries.size());
    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(entries.size());

    for (const auto& e : entries) {
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = g->set;
        w.dstBinding = e.binding;
        w.dstArrayElement = e.arrayElement;
        w.descriptorCount = 1;
        w.descriptorType = ToVkDescriptorType(e.type);

        if (e.type == BindingType::UniformBuffer ||
            e.type == BindingType::UniformBufferDynamic ||
            e.type == BindingType::StorageBuffer) {
            auto* b = GetBuffer(e.buffer);
            if (!b) continue;
            VkDescriptorBufferInfo bi{};
            bi.buffer = b->gpu.handle;
            bi.offset = e.bufferOffset;
            bi.range = (e.bufferRange == 0) ? VK_WHOLE_SIZE : e.bufferRange;
            bufInfos.push_back(bi);
            w.pBufferInfo = &bufInfos.back();
        } else if (e.type == BindingType::Sampler) {
            auto* smp = GetSampler(e.sampler);
            if (!smp) continue;
            VkDescriptorImageInfo ii{};
            ii.sampler = smp->sampler;
            imgInfos.push_back(ii);
            w.pImageInfo = &imgInfos.back();
        } else {
            VkImageView view = VK_NULL_HANDLE;
            bool isDepth = false;
            if (e.textureView.IsValid()) {
                if (auto* v = GetTextureView(e.textureView)) {
                    view = v->view;
                    if (auto* p = GetTexture(v->parentTex)) isDepth = IsDepthFormat(p->desc.format);
                }
            } else if (e.texture.IsValid()) {
                if (auto* t = GetTexture(e.texture)) {
                    view = t->gpu.view;
                    isDepth = IsDepthFormat(t->desc.format);
                }
            }
            if (view == VK_NULL_HANDLE) continue;

            VkDescriptorImageInfo ii{};
            ii.imageView = view;
            ii.imageLayout = (e.type == BindingType::StorageTexture)
                ? VK_IMAGE_LAYOUT_GENERAL
                : ToVkLayout(e.textureState, isDepth);
            imgInfos.push_back(ii);
            w.pImageInfo = &imgInfos.back();
        }
        writes.push_back(w);
    }

    if (!writes.empty()) {
        vkUpdateDescriptorSets(mCtx.GetDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    }
}

void VulkanRhiDevice::DestroyBindGroup(BindGroupHandle& group) {
    if (auto* g = GetBindGroup(group)) {
        if (g->set && g->ownerPool) {
            vkFreeDescriptorSets(mCtx.GetDevice(), g->ownerPool, 1, &g->set);
        }
    }
    mBindGroups.Release(group);
    group = {};
}

// ============================================================================
// RenderPass / Framebuffer Cache & Graphics/Compute Pipelines
// ============================================================================

VkRenderPass VulkanRhiDevice::GetOrCreateRenderPass(const RenderPassKey& key) {
    auto it = mRenderPassCache.find(key);
    if (it != mRenderPassCache.end()) return it->second;

    std::array<VkAttachmentDescription, 9> atts{};
    std::array<VkAttachmentReference, 8> colorRefs{};
    uint32_t attCount = 0;

    for (uint32_t i = 0; i < key.colorCount; ++i) {
        auto& a = atts[attCount];
        a.format = key.colorFormats[i];
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = key.colorLoads[i];
        a.storeOp = key.colorStores[i];
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = key.colorInitLayouts[i];
        a.finalLayout = key.colorFinalLayouts[i];
        colorRefs[i] = {attCount, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        ++attCount;
    }

    VkAttachmentReference depthRef{};
    if (key.hasDepth) {
        auto& d = atts[attCount];
        d.format = key.depthFormat;
        d.samples = VK_SAMPLE_COUNT_1_BIT;
        d.loadOp = key.depthLoad;
        d.storeOp = key.depthStore;
        d.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        d.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        d.initialLayout = key.depthInitLayout;
        d.finalLayout = key.depthFinalLayout;
        depthRef = {attCount, key.depthReadOnly ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
        ++attCount;
    }

    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = key.colorCount;
    subpass.pColorAttachments = key.colorCount ? colorRefs.data() : nullptr;
    subpass.pDepthStencilAttachment = key.hasDepth ? &depthRef : nullptr;

    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT;
    deps[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                           VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = attCount;
    rpci.pAttachments = atts.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;

    VkRenderPass rp = VK_NULL_HANDLE;
    VkResult rpRc = vkCreateRenderPass(mCtx.GetDevice(), &rpci, nullptr, &rp);
    if (rpRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::GetOrCreateRenderPass: vkCreateRenderPass failed (%s)", VkResultToString(rpRc));
        return VK_NULL_HANDLE;
    }
    mRenderPassCache.emplace(key, rp);
    return rp;
}

VkFramebuffer VulkanRhiDevice::GetOrCreateFramebuffer(const FramebufferKey& key) {
    auto it = mFramebufferCache.find(key);
    if (it != mFramebufferCache.end()) return it->second;

    VkFramebufferCreateInfo fbci{};
    fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
    fbci.renderPass = key.rp;
    fbci.attachmentCount = key.viewCount;
    fbci.pAttachments = key.views.data();
    fbci.width = key.width;
    fbci.height = key.height;
    fbci.layers = 1;

    VkFramebuffer fb = VK_NULL_HANDLE;
    VkResult fbRc = vkCreateFramebuffer(mCtx.GetDevice(), &fbci, nullptr, &fb);
    if (fbRc != VK_SUCCESS) {
        MNR_LOG_ERROR("VulkanRhiDevice::GetOrCreateFramebuffer: vkCreateFramebuffer failed (%s)", VkResultToString(fbRc));
        return VK_NULL_HANDLE;
    }
    mFramebufferCache.emplace(key, fb);
    return fb;
}

void VulkanRhiDevice::PurgeFramebuffersUsingView(VkImageView view) {
    if (view == VK_NULL_HANDLE) return;
    VkDevice dev = mCtx.GetDevice();
    for (auto it = mFramebufferCache.begin(); it != mFramebufferCache.end(); ) {
        bool uses = false;
        for (uint32_t i = 0; i < it->first.viewCount; ++i) {
            if (it->first.views[i] == view) { uses = true; break; }
        }
        if (uses) {
            if (it->second) vkDestroyFramebuffer(dev, it->second, nullptr);
            it = mFramebufferCache.erase(it);
        } else {
            ++it;
        }
    }
}

VulkanRhiDevice::RenderPassKey VulkanRhiDevice::BuildCompatibleRenderPassKey(const GraphicsPipelineDesc& desc) const {
    RenderPassKey rpKey{};
    rpKey.colorCount = static_cast<uint32_t>(std::min<size_t>(desc.colorFormats.size(), 8));
    for (uint32_t i = 0; i < rpKey.colorCount; ++i) {
        rpKey.colorFormats[i] = ToVkFormat(desc.colorFormats[i]);
        rpKey.colorLoads[i] = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        rpKey.colorStores[i] = VK_ATTACHMENT_STORE_OP_STORE;
        rpKey.colorInitLayouts[i] = VK_IMAGE_LAYOUT_UNDEFINED;
        rpKey.colorFinalLayouts[i] = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    if (desc.depthFormat != Format::Undefined) {
        rpKey.hasDepth = true;
        rpKey.depthFormat = ToVkFormat(desc.depthFormat);
        rpKey.depthReadOnly = !desc.depthWrite;
        if (rpKey.depthReadOnly) {
            // VUID-VkRenderPassCreateInfo-pAttachments-00836: read-only depth must NOT use LOAD_OP_CLEAR!
            rpKey.depthLoad = VK_ATTACHMENT_LOAD_OP_LOAD;
            rpKey.depthStore = VK_ATTACHMENT_STORE_OP_STORE;
            rpKey.depthInitLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
            rpKey.depthFinalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        } else {
            rpKey.depthLoad = VK_ATTACHMENT_LOAD_OP_CLEAR;
            rpKey.depthStore = VK_ATTACHMENT_STORE_OP_STORE;
            rpKey.depthInitLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            rpKey.depthFinalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
        }
    }
    return rpKey;
}

PipelineHandle VulkanRhiDevice::CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    std::vector<VkDescriptorSetLayout> setLayouts;
    setLayouts.reserve(desc.bindGroupLayouts.size());
    for (BindGroupLayoutHandle lh : desc.bindGroupLayouts) {
        auto* l = GetBindGroupLayout(lh);
        if (!l) {
            MNR_LOG_ERROR("VulkanRhiDevice::CreateGraphicsPipeline('%s'): invalid BindGroupLayoutHandle!",
                          desc.debugName ? desc.debugName : "?");
            return {};
        }
        setLayouts.push_back(l->layout);
    }

    std::vector<VkPushConstantRange> pcRanges;
    if (desc.pushConstantSize > 0) {
        pcRanges.push_back({ToVkShaderStages(desc.pushConstantStages), 0, desc.pushConstantSize});
    }
    VkPipelineLayout pipeLayout = mnr::rhi::CreatePipelineLayout(mCtx, setLayouts, pcRanges);
    if (pipeLayout == VK_NULL_HANDLE) return {};

    // Build compatible VkRenderPass from attachment formats (decoupled from per-pass execution LoadOp/StoreOp)
    const RenderPassKey rpKey = BuildCompatibleRenderPassKey(desc);
    VkRenderPass compatRp = GetOrCreateRenderPass(rpKey);
    if (compatRp == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(mCtx.GetDevice(), pipeLayout, nullptr);
        return {};
    }

    mnr::rhi::VkGraphicsPipelineDesc vkDesc{};
    vkDesc.vertSpvPath = ResolveSpvPath(desc.vertShader);
    vkDesc.fragSpvPath = ResolveSpvPath(desc.fragShader);
    vkDesc.renderPass = compatRp;
    vkDesc.layout = pipeLayout;
    vkDesc.colorAttachmentCount = rpKey.colorCount;
    vkDesc.depthTest = desc.depthTest;
    vkDesc.depthWrite = desc.depthWrite;
    vkDesc.alphaBlend = desc.alphaBlend;
    vkDesc.depthCompareOp = ToVkCompareOp(desc.depthCompare);
    vkDesc.cullMode = ToVkCullMode(desc.cullMode);
    vkDesc.frontFace = ToVkFrontFace(desc.frontFace);
    for (const auto& vb : desc.vertexBindings) {
        vkDesc.vertexBindings.push_back({vb.binding, vb.stride, VK_VERTEX_INPUT_RATE_VERTEX});
    }
    for (const auto& va : desc.vertexAttributes) {
        vkDesc.vertexAttributes.push_back({va.location, va.binding, ToVkFormat(va.format), va.offset});
    }

    VkPipeline pipe = mnr::rhi::CreateGraphicsPipeline(mCtx, vkDesc);
    if (pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(mCtx.GetDevice(), pipeLayout, nullptr);
        return {};
    }
    PipelineSlot slot{};
    slot.pipeline = pipe;
    slot.layout = pipeLayout;
    slot.layouts = desc.bindGroupLayouts;
    slot.isCompute = false;
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

PipelineHandle VulkanRhiDevice::CreateComputePipeline(const ComputePipelineDesc& desc) {
    std::vector<VkDescriptorSetLayout> setLayouts;
    setLayouts.reserve(desc.bindGroupLayouts.size());
    for (BindGroupLayoutHandle lh : desc.bindGroupLayouts) {
        auto* l = GetBindGroupLayout(lh);
        if (!l) {
            MNR_LOG_ERROR("VulkanRhiDevice::CreateComputePipeline('%s'): invalid BindGroupLayoutHandle!",
                          desc.debugName ? desc.debugName : "?");
            return {};
        }
        setLayouts.push_back(l->layout);
    }

    std::vector<VkPushConstantRange> pcRanges;
    if (desc.pushConstantSize > 0) {
        pcRanges.push_back({VK_SHADER_STAGE_COMPUTE_BIT, 0, desc.pushConstantSize});
    }
    VkPipelineLayout pipeLayout = mnr::rhi::CreatePipelineLayout(mCtx, setLayouts, pcRanges);
    if (pipeLayout == VK_NULL_HANDLE) return {};
    VkPipeline pipe = mnr::rhi::CreateComputePipeline(mCtx, ResolveSpvPath(desc.compShader), pipeLayout);
    if (pipe == VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(mCtx.GetDevice(), pipeLayout, nullptr);
        return {};
    }
    PipelineSlot slot{};
    slot.pipeline = pipe;
    slot.layout = pipeLayout;
    slot.layouts = desc.bindGroupLayouts;
    slot.isCompute = true;
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

void VulkanRhiDevice::DestroyPipeline(PipelineHandle& pipeline) {
    if (auto* p = GetPipeline(pipeline)) {
        VkDevice dev = mCtx.GetDevice();
        if (p->pipeline) vkDestroyPipeline(dev, p->pipeline, nullptr);
        if (p->layout) vkDestroyPipelineLayout(dev, p->layout, nullptr);
    }
    mPipelines.Release(pipeline);
    pipeline = {};
}

} // namespace mnr::rhi
