#pragma once

#include <cstdint>

namespace mnr {

// Pluggable execution backend abstraction for future hardware-accelerated ML paths
enum class NeuralBackendKind : uint32_t {
    VulkanComputeFP32 = 0,     // Universal baseline (Windows, Qualcomm, MTK, iOS MoltenVK)
    VulkanComputeFP16 = 1,     // Half-precision storage & math (VK_KHR_shader_float16_int8)
    VulkanCooperativeVector = 2,// Shader-inline tiny MLP matrix hardware (VK_NV/KHR_cooperative_vector)
    ArmVulkanDataGraph = 3     // Graph-level ML inference (VK_ARM_tensors + VK_ARM_data_graph / VGF)
};

inline const char* NeuralBackendName(NeuralBackendKind kind) {
    switch (kind) {
        case NeuralBackendKind::VulkanComputeFP32: return "Vulkan Compute (FP32)";
        case NeuralBackendKind::VulkanComputeFP16: return "Vulkan Compute (FP16)";
        case NeuralBackendKind::VulkanCooperativeVector: return "Vulkan Cooperative Vectors";
        case NeuralBackendKind::ArmVulkanDataGraph: return "Arm Vulkan Data Graph (VGF)";
        default: return "Unknown";
    }
}

} // namespace mnr
