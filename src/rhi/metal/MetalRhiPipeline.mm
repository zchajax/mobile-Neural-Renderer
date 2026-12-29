#include "rhi/metal/MetalRhiInternal.h"
#include "core/FileSystem.h"
#include "core/Log.h"

#if defined(MNR_ENABLE_METAL)

#include <algorithm>

namespace mnr::rhi {

namespace {

// Inline minimal MSL blit shader for scaled BlitTexture() calls
const char* kMtlBlitShaderSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct BlitOut { float4 pos [[position]]; float2 uv; };
vertex BlitOut mnr_blit_vs(uint vid [[vertex_id]]) {
    BlitOut o;
    float2 p = float2((vid << 1) & 2, vid & 2);
    o.uv = p;
    o.pos = float4(p * 2.0 - 1.0, 0.0, 1.0);
    o.pos.y = -o.pos.y;
    return o;
}
fragment float4 mnr_blit_fs(BlitOut in [[stage_in]], texture2d<float> src [[texture(0)]], sampler smp [[sampler(0)]]) {
    return src.sample(smp, in.uv);
}
)";

} // namespace

// ============================================================================
// Tier-2 Argument Buffer BindGroupLayouts & BindGroups
// ============================================================================

BindGroupLayoutHandle MetalRhiDevice::CreateBindGroupLayout(const BindGroupLayoutDesc& desc) {
    NSMutableArray<MTLArgumentDescriptor*>* args = [NSMutableArray arrayWithCapacity:desc.entries.size()];
    for (const auto& e : desc.entries) {
        MTLArgumentDescriptor* ad = [MTLArgumentDescriptor argumentDescriptor];
        ad.index = e.binding;
        ad.arrayLength = (e.count > 1u) ? e.count : 0u;
        switch (e.type) {
            case BindingType::UniformBuffer:
            case BindingType::UniformBufferDynamic:
                ad.dataType = MTLDataTypePointer;
                ad.access = MTLArgumentAccessReadOnly;
                break;
            case BindingType::StorageBuffer:
                ad.dataType = MTLDataTypePointer;
                ad.access = MTLArgumentAccessReadWrite;
                break;
            case BindingType::SampledTexture:
                ad.dataType = MTLDataTypeTexture;
                ad.textureType = ToMtlTextureType(e.textureType);
                ad.access = MTLArgumentAccessReadOnly;
                break;
            case BindingType::StorageTexture:
                ad.dataType = MTLDataTypeTexture;
                ad.textureType = ToMtlTextureType(e.textureType);
                ad.access = MTLArgumentAccessReadWrite;
                break;
            case BindingType::Sampler:
                ad.dataType = MTLDataTypeSampler;
                ad.access = MTLArgumentAccessReadOnly;
                break;
        }
        [args addObject:ad];
    }

    id<MTLArgumentEncoder> enc = (args.count > 0) ? [mDevice newArgumentEncoderWithArguments:args] : nil;
    if (args.count > 0 && !enc) return {};
    const uint64_t encLen = enc ? static_cast<uint64_t>(enc.encodedLength) : 0ull;
    if (enc && desc.debugName) enc.label = [NSString stringWithUTF8String:desc.debugName];

    std::vector<uint32_t> dynBindings;
    for (const auto& e : desc.entries) {
        if (e.type == BindingType::UniformBufferDynamic) {
            dynBindings.push_back(e.binding);
        }
    }
    std::sort(dynBindings.begin(), dynBindings.end());

    return mBindGroupLayouts.Allocate(
        BindGroupLayoutSlot{desc, enc, encLen, std::move(dynBindings)}, desc.debugName);
}

void MetalRhiDevice::DestroyBindGroupLayout(BindGroupLayoutHandle& layout) {
    mBindGroupLayouts.Release(layout);
    layout = {};
}

BindGroupHandle MetalRhiDevice::CreateBindGroup(const BindGroupDesc& desc) {
    auto* l = GetBindGroupLayout(desc.layout);
    if (!l) return {};

    id<MTLBuffer> argBuf = nil;
    if (l->encodedLength > 0) {
        argBuf = [mDevice newBufferWithLength:l->encodedLength options:MTLResourceStorageModeShared];
        if (!argBuf) return {};
    }
    if (argBuf && desc.debugName) argBuf.label = [NSString stringWithUTF8String:desc.debugName];

    BindGroupSlot slot{};
    slot.layout = desc.layout;
    slot.argBuffer = argBuf;
    BindGroupHandle handle = mBindGroups.Allocate(std::move(slot), desc.debugName);
    if (!desc.entries.empty()) {
        UpdateBindGroup(handle, desc.entries);
    }
    return handle;
}

void MetalRhiDevice::UpdateBindGroup(BindGroupHandle group, const std::vector<BindGroupEntry>& entries) {
    auto* g = GetBindGroup(group);
    if (!g || !g->argBuffer) return;
    auto* l = GetBindGroupLayout(g->layout);
    if (!l || !l->argEncoder) return;

    [l->argEncoder setArgumentBuffer:g->argBuffer offset:0];

    auto findStages = [&](uint32_t binding) -> ShaderStage {
        for (const auto& le : l->desc.entries) {
            if (le.binding == binding) return le.stages;
        }
        return ShaderStage::All;
    };

    auto upsertRes = [&](const BoundResource& br) {
        for (auto& existing : g->resources) {
            if (existing.binding == br.binding && existing.arrayElement == br.arrayElement) {
                existing = br;
                return;
            }
        }
        g->resources.push_back(br);
    };

    for (const auto& e : entries) {
        const NSUInteger slotIdx = e.binding + e.arrayElement;
        const ShaderStage st = findStages(e.binding);
        if (e.type == BindingType::UniformBuffer ||
            e.type == BindingType::UniformBufferDynamic ||
            e.type == BindingType::StorageBuffer) {
            auto* b = GetBuffer(e.buffer);
            if (!b || !b->buffer) continue;
            [l->argEncoder setBuffer:b->buffer offset:e.bufferOffset atIndex:slotIdx];
            upsertRes({e.binding, e.arrayElement, e.type, st, e.buffer, {}, {}, e.bufferOffset,
                       e.type == BindingType::StorageBuffer});
        } else if (e.type == BindingType::Sampler) {
            auto* s = GetSampler(e.sampler);
            if (!s || !s->sampler) continue;
            [l->argEncoder setSamplerState:s->sampler atIndex:slotIdx];
        } else {
            id<MTLTexture> tex = nil;
            if (e.textureView.IsValid()) {
                if (auto* v = GetTextureView(e.textureView)) tex = v->view;
            } else if (auto* t = GetTexture(e.texture)) {
                tex = (e.type == BindingType::StorageTexture)
                          ? t->texture
                          : (t->defaultView ? t->defaultView : t->texture);
            }
            if (!tex) continue;
            [l->argEncoder setTexture:tex atIndex:slotIdx];
            upsertRes({e.binding, e.arrayElement, e.type, st, {}, e.texture, e.textureView, 0,
                       e.type == BindingType::StorageTexture});
        }
    }
}

void MetalRhiDevice::DestroyBindGroup(BindGroupHandle& group) {
    mBindGroups.Release(group);
    group = {};
}

// ============================================================================
// Shader Loading (Precompiled .metallib First, Runtime .metal Source Fallback)
// ============================================================================

id<MTLFunction> MetalRhiDevice::LoadMetalFunction(const std::string& logicalStem) {
    if (logicalStem.empty()) return nil;
    auto it = mShaderLibraries.find(logicalStem);
    id<MTLLibrary> lib = (it != mShaderLibraries.end()) ? it->second : nil;

    if (!lib) {
        // 1. Prefer offline precompiled binary .metallib for instant Release cold-start (zero runtime MSL compilation)
        std::vector<uint8_t> binBytes;
        const std::string libCandidates[3] = {
            "shaders_msl/" + logicalStem + ".metallib",
            "shaders/" + logicalStem + ".metallib",
            logicalStem + ".metallib"
        };
        for (const auto& c : libCandidates) {
            if (FileSystem::ReadBinary(c, binBytes) && !binBytes.empty()) {
                dispatch_data_t data = dispatch_data_create(
                    binBytes.data(), binBytes.size(),
                    nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
                if (!data) continue;
                NSError* err = nil;
                lib = [mDevice newLibraryWithData:data error:&err];
                if (lib) {
                    mShaderLibraries[logicalStem] = lib;
                    break;
                }
                MNR_LOG_WARN("MetalRhiDevice: precompiled '%s' failed to load (%s); falling back to .metal source",
                             c.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
            }
        }
    }

    if (!lib) {
        // 2. Development / fallback path: compile .metal source at runtime
        std::vector<uint8_t> bytes;
        const std::string srcCandidates[3] = {
            "shaders_msl/" + logicalStem + ".metal",
            "shaders/" + logicalStem + ".metal",
            logicalStem + ".metal"
        };
        bool found = false;
        for (const auto& c : srcCandidates) {
            if (FileSystem::ReadBinary(c, bytes) && !bytes.empty()) {
                found = true;
                break;
            }
        }
        if (!found) {
            MNR_LOG_ERROR("MetalRhiDevice: missing MSL shader '%s.metallib' / '%s.metal'",
                          logicalStem.c_str(), logicalStem.c_str());
            return nil;
        }
        NSString* src = [[NSString alloc] initWithBytes:bytes.data()
                                                 length:bytes.size()
                                               encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = YES;
        if (@available(iOS 15.0, macOS 12.0, *)) {
            opts.languageVersion = MTLLanguageVersion2_4;
        }
        NSError* err = nil;
        lib = [mDevice newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            MNR_LOG_ERROR("MetalRhiDevice: MSL compile failed for '%s': %s",
                          logicalStem.c_str(), err ? [[err localizedDescription] UTF8String] : "unknown");
            return nil;
        }
        mShaderLibraries[logicalStem] = lib;
    }

    id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
    if (!fn) fn = [lib newFunctionWithName:@"main"];
    return fn;
}

id<MTLRenderPipelineState> MetalRhiDevice::GetOrCreateBlitPipeline(MTLPixelFormat dstFmt) {
    const uint32_t key = static_cast<uint32_t>(dstFmt);
    auto it = mBlitPipelines.find(key);
    if (it != mBlitPipelines.end()) return it->second;

    if (!mBlitLibrary) {
        NSError* err = nil;
        mBlitLibrary = [mDevice newLibraryWithSource:[NSString stringWithUTF8String:kMtlBlitShaderSrc]
                                             options:nil
                                               error:&err];
        if (!mBlitLibrary) return nil;
    }
    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
    rpd.vertexFunction = [mBlitLibrary newFunctionWithName:@"mnr_blit_vs"];
    rpd.fragmentFunction = [mBlitLibrary newFunctionWithName:@"mnr_blit_fs"];
    rpd.colorAttachments[0].pixelFormat = dstFmt;
    NSError* err = nil;
    id<MTLRenderPipelineState> pipe = [mDevice newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (pipe) mBlitPipelines[key] = pipe;
    return pipe;
}

PipelineHandle MetalRhiDevice::CreateGraphicsPipeline(const GraphicsPipelineDesc& desc) {
    id<MTLFunction> vs = LoadMetalFunction(desc.vertShader);
    if (!vs) return {};
    id<MTLFunction> fs = nil;
    if (!desc.fragShader.empty()) {
        fs = LoadMetalFunction(desc.fragShader);
        if (!fs) {
            MNR_LOG_ERROR("MetalRhiDevice: CreateGraphicsPipeline '%s' failed to load fragment shader '%s'!",
                          desc.debugName ? desc.debugName : "?", desc.fragShader.c_str());
            return {};
        }
    }

    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
    if (desc.debugName) rpd.label = [NSString stringWithUTF8String:desc.debugName];
    rpd.vertexFunction = vs;
    rpd.fragmentFunction = fs;

    if (!desc.vertexBindings.empty() || !desc.vertexAttributes.empty()) {
        MTLVertexDescriptor* vd = [MTLVertexDescriptor vertexDescriptor];
        for (const auto& vb : desc.vertexBindings) {
            const uint32_t bufIdx = MetalVertexBufferIndex(vb.binding);
            vd.layouts[bufIdx].stride = vb.stride;
            vd.layouts[bufIdx].stepFunction = MTLVertexStepFunctionPerVertex;
            vd.layouts[bufIdx].stepRate = 1;
        }
        for (const auto& va : desc.vertexAttributes) {
            vd.attributes[va.location].format = ToMtlVertexFormat(va.format);
            vd.attributes[va.location].offset = va.offset;
            vd.attributes[va.location].bufferIndex = MetalVertexBufferIndex(va.binding);
        }
        rpd.vertexDescriptor = vd;
    }

    for (size_t i = 0; i < desc.colorFormats.size(); ++i) {
        MTLRenderPipelineColorAttachmentDescriptor* ca = rpd.colorAttachments[i];
        ca.pixelFormat = ToMtlPixelFormat(desc.colorFormats[i]);
        if (desc.alphaBlend) {
            ca.blendingEnabled = YES;
            ca.rgbBlendOperation = MTLBlendOperationAdd;
            ca.alphaBlendOperation = MTLBlendOperationAdd;
            ca.sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            ca.destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            ca.sourceAlphaBlendFactor = MTLBlendFactorOne;
            ca.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
    }

    if (desc.depthFormat != Format::Undefined) {
        rpd.depthAttachmentPixelFormat = ToMtlPixelFormat(desc.depthFormat);
    }

    NSError* err = nil;
    id<MTLRenderPipelineState> pipe = [mDevice newRenderPipelineStateWithDescriptor:rpd error:&err];
    if (!pipe) {
        MNR_LOG_ERROR("MetalRhiDevice: CreateGraphicsPipeline '%s' failed: %s",
                      desc.debugName ? desc.debugName : "?",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        return {};
    }

    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = desc.depthTest ? ToMtlCompare(desc.depthCompare) : MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = desc.depthWrite ? YES : NO;
    id<MTLDepthStencilState> dsState = [mDevice newDepthStencilStateWithDescriptor:dsd];

    PipelineSlot slot{};
    slot.isCompute = false;
    slot.renderPipe = pipe;
    slot.depthStencil = dsState;
    slot.layouts = desc.bindGroupLayouts;
    slot.cullMode = desc.cullMode;
    slot.frontFace = desc.frontFace;
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

PipelineHandle MetalRhiDevice::CreateComputePipeline(const ComputePipelineDesc& desc) {
    id<MTLFunction> cs = LoadMetalFunction(desc.compShader);
    if (!cs) return {};

    NSError* err = nil;
    id<MTLComputePipelineState> pipe = [mDevice newComputePipelineStateWithFunction:cs error:&err];
    if (!pipe) {
        MNR_LOG_ERROR("MetalRhiDevice: CreateComputePipeline '%s' failed: %s",
                      desc.debugName ? desc.debugName : "?",
                      err ? [[err localizedDescription] UTF8String] : "unknown");
        return {};
    }

    PipelineSlot slot{};
    slot.isCompute = true;
    slot.computePipe = pipe;
    slot.layouts = desc.bindGroupLayouts;
    slot.threadsPerThreadgroup = MTLSizeMake(
        std::max(1u, desc.workgroupSizeX),
        std::max(1u, desc.workgroupSizeY),
        std::max(1u, desc.workgroupSizeZ));
    return mPipelines.Allocate(std::move(slot), desc.debugName);
}

void MetalRhiDevice::DestroyPipeline(PipelineHandle& pipeline) {
    mPipelines.Release(pipeline);
    pipeline = {};
}

} // namespace mnr::rhi

#endif // MNR_ENABLE_METAL
