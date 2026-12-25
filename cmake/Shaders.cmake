# Auto-discover GLSL -> SPIR-V compiler (Vulkan SDK, Android NDK, or PATH)
function(mnr_find_shader_compiler OUT_COMPILER OUT_KIND)
    set(_hints "")
    if(DEFINED ENV{VULKAN_SDK})
        list(APPEND _hints "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    endif()
    if(DEFINED ANDROID_NDK)
        list(APPEND _hints
            "${ANDROID_NDK}/shader-tools/windows-x86_64"
            "${ANDROID_NDK}/shader-tools/darwin-x86_64"
            "${ANDROID_NDK}/shader-tools/linux-x86_64"
        )
    endif()
    if(DEFINED ENV{ANDROID_HOME})
        file(GLOB _ndk_dirs "$ENV{ANDROID_HOME}/ndk/*")
        foreach(_d ${_ndk_dirs})
            list(APPEND _hints "${_d}/shader-tools/windows-x86_64" "${_d}/shader-tools/darwin-x86_64" "${_d}/shader-tools/linux-x86_64")
        endforeach()
    endif()
    if(WIN32 AND DEFINED ENV{LOCALAPPDATA})
        file(GLOB _local_ndk_dirs "$ENV{LOCALAPPDATA}/Android/Sdk/ndk/*")
        foreach(_d ${_local_ndk_dirs})
            list(APPEND _hints "${_d}/shader-tools/windows-x86_64")
        endforeach()
    endif()

    find_program(_glslc NAMES glslc HINTS ${_hints})
    if(_glslc)
        set(${OUT_COMPILER} "${_glslc}" PARENT_SCOPE)
        set(${OUT_KIND} "glslc" PARENT_SCOPE)
        return()
    endif()

    find_program(_glslang NAMES glslangValidator glslang HINTS ${_hints})
    if(_glslang)
        set(${OUT_COMPILER} "${_glslang}" PARENT_SCOPE)
        set(${OUT_KIND} "glslang" PARENT_SCOPE)
        return()
    endif()

    message(FATAL_ERROR
        "Could not find 'glslc' or 'glslangValidator'. "
        "Please install Vulkan SDK or Android NDK, or pass -DMNR_GLSLC=/path/to/glslc."
    )
endfunction()

function(mnr_add_shader_target TARGET_NAME)
    cmake_parse_arguments(ARG "" "SOURCE_DIR;OUTPUT_DIR" "" ${ARGN})

    if(DEFINED MNR_GLSLC AND EXISTS "${MNR_GLSLC}")
        set(SHADER_COMPILER "${MNR_GLSLC}")
        set(COMPILER_KIND "glslc")
    else()
        mnr_find_shader_compiler(SHADER_COMPILER COMPILER_KIND)
    endif()

    message(STATUS "[MNR] Shader compiler (${COMPILER_KIND}): ${SHADER_COMPILER}")

    file(GLOB SHADER_SOURCES CONFIGURE_DEPENDS
        "${ARG_SOURCE_DIR}/*.vert"
        "${ARG_SOURCE_DIR}/*.frag"
        "${ARG_SOURCE_DIR}/*.comp"
    )
    file(GLOB SHADER_INCLUDES CONFIGURE_DEPENDS
        "${ARG_SOURCE_DIR}/common/*.glsl"
    )

    set(SPV_OUTPUTS "")
    file(MAKE_DIRECTORY "${ARG_OUTPUT_DIR}")

    foreach(SHADER ${SHADER_SOURCES})
        get_filename_component(FILE_NAME "${SHADER}" NAME)
        set(SPV_OUT "${ARG_OUTPUT_DIR}/${FILE_NAME}.spv")

        if(COMPILER_KIND STREQUAL "glslc")
            add_custom_command(
                OUTPUT "${SPV_OUT}"
                COMMAND "${SHADER_COMPILER}"
                    --target-env=vulkan1.1
                    -O
                    -I "${ARG_SOURCE_DIR}"
                    "${SHADER}"
                    -o "${SPV_OUT}"
                DEPENDS "${SHADER}" ${SHADER_INCLUDES}
                COMMENT "Compiling GLSL -> SPIR-V: ${FILE_NAME}"
                VERBATIM
            )
        else()
            add_custom_command(
                OUTPUT "${SPV_OUT}"
                COMMAND "${SHADER_COMPILER}"
                    --target-env vulkan1.1
                    -V
                    -I"${ARG_SOURCE_DIR}"
                    "${SHADER}"
                    -o "${SPV_OUT}"
                DEPENDS "${SHADER}" ${SHADER_INCLUDES}
                COMMENT "Compiling GLSL -> SPIR-V: ${FILE_NAME}"
                VERBATIM
            )
        endif()

        list(APPEND SPV_OUTPUTS "${SPV_OUT}")
    endforeach()

    add_custom_target(${TARGET_NAME} ALL DEPENDS ${SPV_OUTPUTS})
endfunction()
