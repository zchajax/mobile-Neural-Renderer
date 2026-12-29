#include "rhi/ShaderReflection.h"
#include "core/Log.h"

#include <algorithm>
#include <cstring>

namespace mnr::rhi {

namespace {

#if defined(MNR_HAS_SHADER_REFLECTION_TABLE)
#include "ShaderReflectionTable.inc"
#else
static constexpr ReflectedBindingEntry kReflectedBindings[] = {
    {0u, 0u, 0u, BindingType::UniformBuffer, TextureType::Tex2D},
};
static constexpr ReflectedShaderEntry kReflectedShaders[] = {
    {"", ShaderStage::None, 0u, 0u, 0u, 0u, 0u, 0u},
};
static constexpr size_t kReflectedShaderCount = 0u;
#endif

} // namespace

const ReflectedShaderEntry* FindShaderReflection(std::string_view logicalStem) {
    if (logicalStem.empty() || kReflectedShaderCount == 0) return nullptr;
    size_t lo = 0;
    size_t hi = kReflectedShaderCount;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        const std::string_view midStem(kReflectedShaders[mid].stem);
        if (midStem < logicalStem) {
            lo = mid + 1;
        } else if (midStem > logicalStem) {
            hi = mid;
        } else {
            return &kReflectedShaders[mid];
        }
    }
    return nullptr;
}

const ReflectedBindingEntry* GetReflectedBindings(const ReflectedShaderEntry& entry) {
    if (entry.bindingCount == 0) return nullptr;
    return &kReflectedBindings[entry.firstBinding];
}

size_t GetReflectedShaderCount() {
    return kReflectedShaderCount;
}

bool BuildBindGroupLayoutDescFromShader(std::string_view logicalStem,
                                        uint32_t setIndex,
                                        BindGroupLayoutDesc& outDesc,
                                        const char* debugName,
                                        const std::vector<uint32_t>& dynamicUniformBindings) {
    outDesc = {};
    const ReflectedShaderEntry* entry = FindShaderReflection(logicalStem);
    if (!entry) {
        MNR_LOG_ERROR("ShaderReflection: no reflection entry found for shader '%.*s'",
                      static_cast<int>(logicalStem.size()), logicalStem.data());
        return false;
    }

    outDesc.debugName = debugName ? debugName : entry->stem;
    const ReflectedBindingEntry* bindings = GetReflectedBindings(*entry);
    for (uint32_t i = 0; i < entry->bindingCount; ++i) {
        const auto& b = bindings[i];
        if (b.set != setIndex) continue;
        BindingType bt = b.type;
        if (bt == BindingType::UniformBuffer &&
            std::find(dynamicUniformBindings.begin(), dynamicUniformBindings.end(), b.binding) != dynamicUniformBindings.end()) {
            bt = BindingType::UniformBufferDynamic;
        }
        outDesc.entries.push_back({b.binding, bt, std::max(1u, b.count), entry->stage, b.textureType});
    }
    std::sort(outDesc.entries.begin(), outDesc.entries.end(),
              [](const BindGroupLayoutEntry& a, const BindGroupLayoutEntry& b) { return a.binding < b.binding; });
    return true;
}

BindGroupLayoutHandle CreateBindGroupLayoutFromShader(IRhiDevice& device,
                                                      std::string_view logicalStem,
                                                      uint32_t setIndex,
                                                      const char* debugName,
                                                      const std::vector<uint32_t>& dynamicUniformBindings) {
    BindGroupLayoutDesc desc{};
    if (!BuildBindGroupLayoutDescFromShader(logicalStem, setIndex, desc, debugName, dynamicUniformBindings)) {
        return {};
    }
    return device.CreateBindGroupLayout(desc);
}

PipelineHandle CreateComputePipelineWithLayoutReflected(IRhiDevice& device,
                                                        std::string_view compShader,
                                                        const std::vector<BindGroupLayoutHandle>& layouts,
                                                        const char* debugName) {
    const ReflectedShaderEntry* entry = FindShaderReflection(compShader);
    if (!entry || entry->stage != ShaderStage::Compute) {
        MNR_LOG_ERROR("CreateComputePipelineWithLayoutReflected: missing compute reflection for '%.*s'",
                      static_cast<int>(compShader.size()), compShader.data());
        return {};
    }
    if (entry->workgroupX == 0 || entry->workgroupY == 0 || entry->workgroupZ == 0) {
        MNR_LOG_ERROR("CreateComputePipelineWithLayoutReflected: invalid workgroup (%u,%u,%u) for '%s'",
                      entry->workgroupX, entry->workgroupY, entry->workgroupZ, entry->stem);
        return {};
    }
    if (entry->pushConstantBytes > 128u) {
        MNR_LOG_ERROR("CreateComputePipelineWithLayoutReflected: push constants %u B exceed 128 B limit for '%s'",
                      entry->pushConstantBytes, entry->stem);
        return {};
    }

    ComputePipelineDesc desc{};
    desc.compShader = entry->stem;
    desc.bindGroupLayouts = layouts;
    desc.pushConstantSize = entry->pushConstantBytes;
    desc.debugName = debugName ? debugName : entry->stem;
    desc.workgroupSizeX = entry->workgroupX;
    desc.workgroupSizeY = entry->workgroupY;
    desc.workgroupSizeZ = entry->workgroupZ;
    return device.CreateComputePipeline(desc);
}

PipelineHandle CreateComputePipelineReflected(IRhiDevice& device,
                                              std::string_view compShader,
                                              BindGroupLayoutHandle& outSet0Layout,
                                              const char* debugName,
                                              const std::vector<uint32_t>& dynamicUniformBindings) {
    outSet0Layout = {};
    BindGroupLayoutHandle layout =
        CreateBindGroupLayoutFromShader(device, compShader, 0u, debugName, dynamicUniformBindings);
    if (!layout.IsValid()) {
        return {};
    }
    PipelineHandle pipe = CreateComputePipelineWithLayoutReflected(device, compShader, {layout}, debugName);
    if (!pipe.IsValid()) {
        device.DestroyBindGroupLayout(layout);
        return {};
    }
    outSet0Layout = layout;
    return pipe;
}

} // namespace mnr::rhi
