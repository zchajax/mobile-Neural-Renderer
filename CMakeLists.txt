cmake_minimum_required(VERSION 3.20)
project(MobileNeuralRenderer VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

# Platform detection
if(ANDROID)
    set(MNR_PLATFORM_ANDROID ON)
    set(MNR_MOBILE ON)
elseif(IOS)
    set(MNR_PLATFORM_IOS ON)
    set(MNR_MOBILE ON)
else()
    set(MNR_PLATFORM_DESKTOP ON)
    set(MNR_MOBILE OFF)
endif()

option(MNR_ENABLE_VALIDATION "Enable Vulkan validation layers in Debug builds when available" ON)
option(MNR_ENABLE_IMGUI "Enable ImGui research control overlay" ON)
option(MNR_COMPILE_SHADERS "Compile GLSL shaders to SPIR-V at build time" ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(Dependencies)
include(Shaders)

# Core library shared across Desktop, Android, and iOS
set(MNR_CORE_SOURCES
    src/core/Log.cpp
    src/core/FileSystem.cpp
    src/rhi/VulkanContext.cpp
    src/rhi/VulkanSwapchain.cpp
    src/rhi/VulkanResources.cpp
    src/rhi/VulkanPipeline.cpp
    src/rhi/GpuProfiler.cpp
    src/render_graph/RenderGraph.cpp
    src/scene/Camera.cpp
    src/scene/Scene.cpp
    src/neural/NeuralWeightBank.cpp
    src/neural/NeuralJobScheduler.cpp
    src/neural/NtcDecoder.cpp
    src/neural/OnnxRuntimeBackend.cpp
    src/neural/AndroidNnapiRuntime.cpp
    src/neural/QualcommQnnRuntime.cpp
    src/neural/MobileNpuBackends.cpp
    src/passes/ShadowMapPass.cpp
    src/passes/GBufferPbrPass.cpp
    src/passes/GtaoPass.cpp
    src/passes/NeuralFeaturePass.cpp
    src/passes/NeuralGiPass.cpp
    src/passes/IblPass.cpp
    src/passes/TranslucentPass.cpp
    src/passes/NeuralUpscalePass.cpp
    src/passes/NeuralMaterialMlpPass.cpp
    src/passes/TaaPass.cpp
    src/passes/BloomPass.cpp
    src/passes/CompositePass.cpp
    src/research/DatasetDumper.cpp
    src/research/BenchmarkRunner.cpp
    src/app/RendererApp.cpp
)

if(MNR_ENABLE_IMGUI)
    list(APPEND MNR_CORE_SOURCES src/app/ImGuiOverlay.cpp)
endif()

if(MNR_PLATFORM_IOS)
    enable_language(OBJCXX)
    option(MNR_ENABLE_COREML "Enable Apple CoreML ANE zero-copy runtime on iOS" ON)
    list(APPEND MNR_CORE_SOURCES src/rhi/IosSharedSurface.mm)
    set_source_files_properties(src/rhi/IosSharedSurface.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    if(MNR_ENABLE_COREML)
        list(APPEND MNR_CORE_SOURCES src/neural/AppleCoreMlRuntime.mm)
        set_source_files_properties(src/neural/AppleCoreMlRuntime.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    endif()
endif()

add_library(mnr_core STATIC ${MNR_CORE_SOURCES})

target_include_directories(mnr_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)

target_compile_definitions(mnr_core PUBLIC
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
    GLM_ENABLE_EXPERIMENTAL
    $<$<NOT:$<BOOL:${MNR_PLATFORM_IOS}>>:VK_NO_PROTOTYPES>
    $<$<BOOL:${MNR_PLATFORM_DESKTOP}>:MNR_PLATFORM_DESKTOP=1>
    $<$<BOOL:${MNR_PLATFORM_ANDROID}>:MNR_PLATFORM_ANDROID=1>
    $<$<BOOL:${MNR_PLATFORM_IOS}>:MNR_PLATFORM_IOS=1>
    $<$<BOOL:${MNR_MOBILE}>:MNR_MOBILE=1>
    $<$<BOOL:${MNR_ENABLE_IMGUI}>:MNR_ENABLE_IMGUI=1>
    $<$<BOOL:${MNR_ENABLE_VALIDATION}>:MNR_ENABLE_VALIDATION=1>
)

if(MSVC)
    target_compile_options(mnr_core PRIVATE /W3 /MP /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX)
else()
    target_compile_options(mnr_core PRIVATE -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers)
endif()

target_link_libraries(mnr_core PUBLIC
    Vulkan::Headers
    volk_headers
    vma_lib
    glm::glm
    cgltf_lib
    stb_lib
)

if(MNR_ENABLE_IMGUI)
    target_link_libraries(mnr_core PUBLIC imgui_lib)
endif()

if(MNR_PLATFORM_DESKTOP)
    target_link_libraries(mnr_core PUBLIC glfw)

    # Auto-detect local ONNX Runtime (+ DirectML) C++ SDK in .tools/onnxruntime for Desktop NPU preview
    set(MNR_ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.tools/onnxruntime" CACHE PATH "Path to ONNX Runtime C++ SDK")
    if(EXISTS "${MNR_ORT_DIR}/include/onnxruntime_cxx_api.h" AND EXISTS "${MNR_ORT_DIR}/lib/onnxruntime.lib")
        message(STATUS "MNR: Enabling Desktop ONNX Runtime NPU preview from ${MNR_ORT_DIR}")
        set(MNR_HAS_ONNXRUNTIME ON)
        target_include_directories(mnr_core PUBLIC "${MNR_ORT_DIR}/include")
        target_link_libraries(mnr_core PUBLIC "${MNR_ORT_DIR}/lib/onnxruntime.lib")
        target_compile_definitions(mnr_core PUBLIC MNR_ENABLE_ONNXRUNTIME=1)
        if(EXISTS "${MNR_ORT_DIR}/include/dml_provider_factory.h")
            target_compile_definitions(mnr_core PUBLIC MNR_ENABLE_DIRECTML=1)
        endif()
    else()
        message(STATUS "MNR: ONNX Runtime SDK not found in ${MNR_ORT_DIR}; Desktop uses Vulkan Compute Fallback")
    endif()
elseif(MNR_PLATFORM_ANDROID)
    # Link Android system libraries by short name (-landroid -llog -ldl) so AGP never bundles NDK stub .so files
    target_link_libraries(mnr_core PUBLIC android log dl)

    # Optional Qualcomm QAIRT / QNN SDK headers for native .bin HTP context binary execution
    set(MNR_QNN_SDK_DIR "" CACHE PATH "Optional path to Qualcomm QAIRT/QNN SDK root (contains include/QNN)")
    if(MNR_QNN_SDK_DIR AND EXISTS "${MNR_QNN_SDK_DIR}/include/QNN/QnnInterface.h")
        message(STATUS "MNR: Enabling Qualcomm QNN HTP native backend from ${MNR_QNN_SDK_DIR}")
        target_include_directories(mnr_core PUBLIC "${MNR_QNN_SDK_DIR}/include/QNN")
        target_compile_definitions(mnr_core PUBLIC MNR_ENABLE_QNN=1)
    endif()
elseif(MNR_PLATFORM_IOS)
    # MoltenVK is linked at the iOS app target level (ios/CMakeLists.txt)
    target_compile_definitions(mnr_core PUBLIC
        VK_USE_PLATFORM_IOS_MVK=1
        VK_USE_PLATFORM_METAL_EXT=1
        $<$<BOOL:${MNR_ENABLE_COREML}>:MNR_ENABLE_COREML=1>
    )
endif()

# Shader compilation target
if(MNR_COMPILE_SHADERS)
    mnr_add_shader_target(mnr_shaders
        SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
        OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders_spv"
    )
    add_dependencies(mnr_core mnr_shaders)
endif()

# Platform entry targets
if(MNR_PLATFORM_DESKTOP)
    add_executable(MobileNeuralRenderer src/platform/desktop_main.cpp)
    target_link_libraries(MobileNeuralRenderer PRIVATE mnr_core)
    if(WIN32)
        target_link_libraries(MobileNeuralRenderer PRIVATE imm32)
    endif()
    if(MSVC)
        target_compile_options(MobileNeuralRenderer PRIVATE /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /DNOMINMAX)
    endif()

    # Copy compiled shaders, neural assets, and ONNX Runtime / DirectML DLLs next to executable
    if(MNR_COMPILE_SHADERS)
        add_custom_command(TARGET MobileNeuralRenderer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:MobileNeuralRenderer>/shaders"
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${CMAKE_BINARY_DIR}/shaders_spv"
                "$<TARGET_FILE_DIR:MobileNeuralRenderer>/shaders"
            COMMENT "Copying compiled SPIR-V shaders to output directory"
        )
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/assets")
        add_custom_command(TARGET MobileNeuralRenderer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:MobileNeuralRenderer>/assets"
            COMMAND ${CMAKE_COMMAND} -E copy_directory_if_different
                "${CMAKE_CURRENT_SOURCE_DIR}/assets"
                "$<TARGET_FILE_DIR:MobileNeuralRenderer>/assets"
            COMMENT "Syncing assets to output directory"
        )
    endif()
    if(MNR_HAS_ONNXRUNTIME AND EXISTS "${MNR_ORT_DIR}/bin")
        add_custom_command(TARGET MobileNeuralRenderer POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                "${MNR_ORT_DIR}/bin"
                "$<TARGET_FILE_DIR:MobileNeuralRenderer>"
            COMMENT "Copying ONNX Runtime & DirectML DLLs next to executable"
        )
    endif()
elseif(MNR_PLATFORM_ANDROID)
    # Android NativeActivity shared library
    set(ANDROID_NATIVE_APP_GLUE_DIR "${ANDROID_NDK}/sources/android/native_app_glue")
    add_library(native_app_glue STATIC "${ANDROID_NATIVE_APP_GLUE_DIR}/android_native_app_glue.c")
    target_include_directories(native_app_glue PUBLIC "${ANDROID_NATIVE_APP_GLUE_DIR}")

    add_library(mnr_android SHARED src/platform/android_main.cpp)
    set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -u ANativeActivity_onCreate")
    target_link_libraries(mnr_android PRIVATE mnr_core native_app_glue)
elseif(MNR_PLATFORM_IOS)
    add_library(mnr_ios STATIC src/platform/ios_bridge.cpp)
    target_link_libraries(mnr_ios PUBLIC mnr_core)
endif()
