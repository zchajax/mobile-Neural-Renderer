#pragma once

#include "rhi/Rhi.h"

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace mnr::rhi {

struct ReflectedBindingEntry {
    uint32_t set = 0;
    uint32_t binding = 0;
    uint32_t count = 1;
    BindingType type = BindingType::UniformBuffer;
    TextureType textureType = TextureType::Tex2D;
};

struct ReflectedShaderEntry {
    const char* stem = "";
    ShaderStage stage = ShaderStage::None;
    uint32_t workgroupX = 0;
    uint32_t workgroupY = 0;
    uint32_t workgroupZ = 0;
    uint32_t pushConstantBytes = 0;
    uint32_t firstBinding = 0;
    uint32_t bindingCount = 0;
};

// Look up build-time SPIR-V reflection metadata by logical stem (e.g. "gtao.comp", "bloom_blur.comp").
// Returns nullptr if not found or reflection table was not generated.
const ReflectedShaderEntry* FindShaderReflection(std::string_view logicalStem);
const ReflectedBindingEntry* GetReflectedBindings(const ReflectedShaderEntry& entry);
size_t GetReflectedShaderCount();

// Build a deterministic BindGroupLayoutDesc (sorted by binding, exact Metal textureType + Vulkan stages)
// for a given descriptor set from build-time SPIR-V reflection.
bool BuildBindGroupLayoutDescFromShader(std::string_view logicalStem,
                                        uint32_t setIndex,
                                        BindGroupLayoutDesc& outDesc,
                                        const char* debugName = nullptr,
                                        const std::vector<uint32_t>& dynamicUniformBindings = {});

BindGroupLayoutHandle CreateBindGroupLayoutFromShader(IRhiDevice& device,
                                                      std::string_view logicalStem,
                                                      uint32_t setIndex = 0,
                                                      const char* debugName = nullptr,
                                                      const std::vector<uint32_t>& dynamicUniformBindings = {});

// One-line compute pipeline + set-0 BindGroupLayout creation driven strictly by SPIR-V reflection:
// automatically derives all set-0 bindings, pushConstantSize, and Metal workgroupSize(X,Y,Z).
// Fails closed and cleans up outSet0Layout on any error.
PipelineHandle CreateComputePipelineReflected(IRhiDevice& device,
                                              std::string_view compShader,
                                              BindGroupLayoutHandle& outSet0Layout,
                                              const char* debugName = nullptr,
                                              const std::vector<uint32_t>& dynamicUniformBindings = {});

// Reflected compute pipeline sharing an existing BindGroupLayout (e.g., FP32/FP16 or sibling shaders)
PipelineHandle CreateComputePipelineWithLayoutReflected(IRhiDevice& device,
                                                        std::string_view compShader,
                                                        const std::vector<BindGroupLayoutHandle>& layouts,
                                                        const char* debugName = nullptr);

} // namespace mnr::rhi
