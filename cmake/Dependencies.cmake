include(FetchContent)

if(POLICY CMP0169)
    cmake_policy(SET CMP0169 OLD)
endif()

set(FETCHCONTENT_QUIET OFF)

# 1-3. Vulkan stack (Vulkan-Headers, volk, VMA) — only needed for Vulkan RHI backends (Win/Android/Linux)
if(NOT IOS)
    FetchContent_Declare(
        vulkan_headers
        GIT_REPOSITORY https://github.com/KhronosGroup/Vulkan-Headers.git
        GIT_TAG        v1.3.296
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(vulkan_headers)

    FetchContent_Declare(
        volk
        GIT_REPOSITORY https://github.com/zeux/volk.git
        GIT_TAG        vulkan-sdk-1.3.296.0
        GIT_SHALLOW    TRUE
    )
    set(VOLK_STATIC_DEFINES "" CACHE STRING "" FORCE)
    FetchContent_GetProperties(volk)
    if(NOT volk_POPULATED)
        FetchContent_Populate(volk)
    endif()

    add_library(volk_headers STATIC "${volk_SOURCE_DIR}/volk.c")
    target_include_directories(volk_headers PUBLIC "${volk_SOURCE_DIR}")
    target_link_libraries(volk_headers PUBLIC Vulkan::Headers)
    if(WIN32)
        target_compile_definitions(volk_headers PUBLIC VK_USE_PLATFORM_WIN32_KHR=1)
    elseif(ANDROID)
        target_compile_definitions(volk_headers PUBLIC VK_USE_PLATFORM_ANDROID_KHR=1)
    elseif(APPLE)
        target_compile_definitions(volk_headers PUBLIC VK_USE_PLATFORM_METAL_EXT=1 VK_USE_PLATFORM_MACOS_MVK=1)
    elseif(UNIX)
        target_compile_definitions(volk_headers PUBLIC VK_USE_PLATFORM_XCB_KHR=1)
        target_link_libraries(volk_headers PUBLIC ${CMAKE_DL_LIBS})
    endif()

    FetchContent_Declare(
        vma
        GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
        GIT_TAG        v3.1.0
        GIT_SHALLOW    TRUE
    )
    FetchContent_GetProperties(vma)
    if(NOT vma_POPULATED)
        FetchContent_Populate(vma)
    endif()

    add_library(vma_lib INTERFACE)
    target_include_directories(vma_lib SYSTEM INTERFACE "${vma_SOURCE_DIR}/include")
    target_compile_definitions(vma_lib INTERFACE
        VMA_STATIC_VULKAN_FUNCTIONS=0
        VMA_DYNAMIC_VULKAN_FUNCTIONS=0
    )
endif()

# 4. GLM
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.1
    GIT_SHALLOW    TRUE
)
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glm)

# 5. cgltf (lightweight single-header glTF 2.0 loader)
FetchContent_Declare(
    cgltf
    GIT_REPOSITORY https://github.com/jkuhlmann/cgltf.git
    GIT_TAG        v1.14
    GIT_SHALLOW    TRUE
)
FetchContent_GetProperties(cgltf)
if(NOT cgltf_POPULATED)
    FetchContent_Populate(cgltf)
endif()
add_library(cgltf_lib INTERFACE)
target_include_directories(cgltf_lib INTERFACE "${cgltf_SOURCE_DIR}")

# 6. stb (stb_image + stb_image_write)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        master
    GIT_SHALLOW    TRUE
)
FetchContent_GetProperties(stb)
if(NOT stb_POPULATED)
    FetchContent_Populate(stb)
endif()
add_library(stb_lib INTERFACE)
target_include_directories(stb_lib INTERFACE "${stb_SOURCE_DIR}")

# 7. GLFW (Desktop only)
if(MNR_PLATFORM_DESKTOP)
    FetchContent_Declare(
        glfw
        GIT_REPOSITORY https://github.com/glfw/glfw.git
        GIT_TAG        3.4
        GIT_SHALLOW    TRUE
    )
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    FetchContent_MakeAvailable(glfw)
endif()

# 8. Dear ImGui (Vulkan + platform backend)
if(MNR_ENABLE_IMGUI)
    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.5
        GIT_SHALLOW    TRUE
    )
    FetchContent_GetProperties(imgui)
    if(NOT imgui_POPULATED)
        FetchContent_Populate(imgui)
    endif()

    set(IMGUI_SOURCES
        "${imgui_SOURCE_DIR}/imgui.cpp"
        "${imgui_SOURCE_DIR}/imgui_draw.cpp"
        "${imgui_SOURCE_DIR}/imgui_tables.cpp"
        "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
    )
    if(MNR_PLATFORM_IOS)
        list(APPEND IMGUI_SOURCES "${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm")
        set_source_files_properties("${imgui_SOURCE_DIR}/backends/imgui_impl_metal.mm"
            PROPERTIES COMPILE_FLAGS "-fobjc-arc")
    else()
        list(APPEND IMGUI_SOURCES "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp")
        if(MNR_PLATFORM_DESKTOP)
            list(APPEND IMGUI_SOURCES "${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp")
        elseif(MNR_PLATFORM_ANDROID)
            list(APPEND IMGUI_SOURCES "${imgui_SOURCE_DIR}/backends/imgui_impl_android.cpp")
        endif()
    endif()

    add_library(imgui_lib STATIC ${IMGUI_SOURCES})
    target_include_directories(imgui_lib PUBLIC
        "${imgui_SOURCE_DIR}"
        "${imgui_SOURCE_DIR}/backends"
    )
    if(NOT MNR_PLATFORM_IOS)
        target_compile_definitions(imgui_lib PUBLIC
            IMGUI_IMPL_VULKAN_NO_PROTOTYPES
            VK_NO_PROTOTYPES
        )
        target_link_libraries(imgui_lib PUBLIC volk_headers Vulkan::Headers)
    endif()
    if(MNR_PLATFORM_DESKTOP)
        target_link_libraries(imgui_lib PUBLIC glfw)
    endif()
endif()
