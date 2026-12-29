# =============================================================================
# Cross-Platform UE-Style Shader Pipeline (Single-Source HLSL):
#   HLSL (.hlsl) --[DXC]--> SPIR-V 1.1 (.spv, Vulkan Win/Android)
#               --[SPIRV-Cross]--> MSL 2.4 Tier-2 Argument Buffers (.metal, iOS/macOS)
# Supports UE-style FP32/FP16 shader permutations from a single HLSL source!
# =============================================================================

function(mnr_find_dxc OUT_DXC)
    get_filename_component(_mnr_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(_hints
        "${_mnr_root}/.tools/dxc/bin/x64"
        "${_mnr_root}/.tools/dxc/bin"
        "${CMAKE_SOURCE_DIR}/.tools/dxc/bin/x64"
        "${CMAKE_SOURCE_DIR}/.tools/dxc/bin"
    )
    if(DEFINED ENV{VULKAN_SDK})
        list(APPEND _hints "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    endif()
    find_program(_dxc NAMES dxc dxc.exe HINTS ${_hints})
    if(_dxc)
        set(${OUT_DXC} "${_dxc}" PARENT_SCOPE)
    else()
        set(${OUT_DXC} "" PARENT_SCOPE)
    endif()
endfunction()

function(mnr_find_spirv_cross OUT_SC)
    get_filename_component(_mnr_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(_hints
        "${_mnr_root}/.tools/spirv-cross/bin"
        "${_mnr_root}/.tools/spirv-cross"
        "${CMAKE_SOURCE_DIR}/.tools/spirv-cross/bin"
        "${CMAKE_SOURCE_DIR}/.tools/spirv-cross"
    )
    if(DEFINED ENV{VULKAN_SDK})
        list(APPEND _hints "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    endif()
    find_program(_sc NAMES spirv-cross spirv-cross.exe HINTS ${_hints})
    if(_sc)
        set(${OUT_SC} "${_sc}" PARENT_SCOPE)
    else()
        set(${OUT_SC} "" PARENT_SCOPE)
    endif()
endfunction()

function(mnr_find_python OUT_PY)
    get_filename_component(_mnr_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(_hints
        "${_mnr_root}/.venv/Scripts"
        "${_mnr_root}/.venv/bin"
    )
    find_program(_py NAMES python3 python python.exe HINTS ${_hints})
    if(_py)
        set(${OUT_PY} "${_py}" PARENT_SCOPE)
    else()
        set(${OUT_PY} "" PARENT_SCOPE)
    endif()
endfunction()

function(mnr_find_spirv_val OUT_VAL)
    set(_hints "")
    if(DEFINED ENV{VULKAN_SDK})
        list(APPEND _hints "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
    endif()
    if(DEFINED ANDROID_NDK AND NOT ANDROID_NDK STREQUAL "")
        list(APPEND _hints
            "${ANDROID_NDK}/shader-tools/windows-x86_64"
            "${ANDROID_NDK}/shader-tools/darwin-x86_64"
            "${ANDROID_NDK}/shader-tools/linux-x86_64"
        )
    endif()
    if(DEFINED ENV{LOCALAPPDATA})
        file(GLOB _ndk_shader_dirs "$ENV{LOCALAPPDATA}/Android/Sdk/ndk/*/shader-tools/windows-x86_64")
        list(APPEND _hints ${_ndk_shader_dirs})
    endif()
    find_program(_val NAMES spirv-val spirv-val.exe HINTS ${_hints})
    if(_val)
        set(${OUT_VAL} "${_val}" PARENT_SCOPE)
    else()
        set(${OUT_VAL} "" PARENT_SCOPE)
    endif()
endfunction()

# Helper to compile one HLSL permutation -> SPIR-V 1.1 (+ MSL 2.4 via SPIRV-Cross)
function(mnr_compile_hlsl_unit DXC_BIN SC_BIN HLSL_SRC HLSL_DIR HLSL_INCLUDES STAGE_EXT DXC_PROFILE OUT_STEM SPV_DIR MSL_DIR EXTRA_DEFINES OUT_TARGETS_VAR)
    set(_spv "${SPV_DIR}/${OUT_STEM}.${STAGE_EXT}.spv")
    set(_dxc_args
        -spirv
        -fspv-target-env=vulkan1.1
        -T ${DXC_PROFILE}
        -E main
        -O3
        -I "${HLSL_DIR}"
        ${EXTRA_DEFINES}
        "${HLSL_SRC}"
        -Fo "${_spv}"
    )

    add_custom_command(
        OUTPUT "${_spv}"
        COMMAND "${DXC_BIN}" ${_dxc_args}
        DEPENDS "${HLSL_SRC}" ${HLSL_INCLUDES}
        COMMENT "DXC HLSL -> SPIR-V 1.1: ${OUT_STEM}.${STAGE_EXT}"
        VERBATIM
    )
    set(_outs "${_spv}")

    if(SC_BIN AND MSL_DIR)
        set(_msl "${MSL_DIR}/${OUT_STEM}.${STAGE_EXT}.metal")
        set(_sc_args
            "${_spv}"
            --msl
            --msl-version 20400
            --msl-ios
            --msl-argument-buffers
            --msl-argument-buffer-tier 1
            --msl-decoration-binding
            --msl-force-active-argument-buffer-resources
            --msl-resource-binding 4294967295 0 29 0 0
            --output "${_msl}"
        )
        if(STAGE_EXT STREQUAL "vert")
            list(APPEND _sc_args --flip-vert-y)
        endif()
        add_custom_command(
            OUTPUT "${_msl}"
            COMMAND "${SC_BIN}" ${_sc_args}
            DEPENDS "${_spv}"
            COMMENT "SPIRV-Cross -> MSL 2.4: ${OUT_STEM}.${STAGE_EXT}.metal"
            VERBATIM
        )
        list(APPEND _outs "${_msl}")
    endif()

    set(${OUT_TARGETS_VAR} "${${OUT_TARGETS_VAR}};${_outs}" PARENT_SCOPE)
endfunction()

function(mnr_add_shader_target TARGET_NAME)
    cmake_parse_arguments(ARG "" "HLSL_DIR;OUTPUT_DIR;MSL_OUTPUT_DIR;REFLECTION_HEADER" "" ${ARGN})

    mnr_find_dxc(DXC_BIN)
    mnr_find_spirv_cross(SC_BIN)
    if(NOT DXC_BIN)
        message(FATAL_ERROR "HLSL compiler (dxc) not found in .tools/dxc, VULKAN_SDK, or PATH!")
    endif()
    message(STATUS "[MNR] HLSL compiler (DXC): ${DXC_BIN}")
    if(SC_BIN)
        message(STATUS "[MNR] Metal cross-compiler (SPIRV-Cross): ${SC_BIN}")
    elseif(MNR_PLATFORM_IOS OR APPLE)
        message(FATAL_ERROR "SPIRV-Cross is required for Apple Metal builds (.metal cross-compilation)!")
    endif()

    file(MAKE_DIRECTORY "${ARG_OUTPUT_DIR}")
    if(ARG_MSL_OUTPUT_DIR)
        file(MAKE_DIRECTORY "${ARG_MSL_OUTPUT_DIR}")
    endif()

    set(ALL_OUTPUTS "")

    file(GLOB HLSL_SOURCES CONFIGURE_DEPENDS
        "${ARG_HLSL_DIR}/*.vert.hlsl"
        "${ARG_HLSL_DIR}/*.frag.hlsl"
        "${ARG_HLSL_DIR}/*.comp.hlsl"
    )
    file(GLOB HLSL_INCLUDES CONFIGURE_DEPENDS
        "${ARG_HLSL_DIR}/common/*.hlsli"
        "${ARG_HLSL_DIR}/neural/*.hlsli"
    )

    # Data-driven shader permutation table (shaders_hlsl/permutations.json)
    set(_perm_manifest "${ARG_HLSL_DIR}/permutations.json")
    set(_perm_count 0)
    set(_matched_perms "")
    if(EXISTS "${_perm_manifest}")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_perm_manifest}")
        file(READ "${_perm_manifest}" _perm_json)
        string(JSON _perm_count LENGTH "${_perm_json}" "permutations")
    else()
        message(WARNING "[MNR] Shader permutation manifest missing: ${_perm_manifest}")
    endif()

    foreach(HSRC ${HLSL_SOURCES})
        get_filename_component(FNAME "${HSRC}" NAME)
        if(FNAME MATCHES "^(.+)\\.(vert|frag|comp)\\.hlsl$")
            set(STEM "${CMAKE_MATCH_1}")
            set(STAGE "${CMAKE_MATCH_2}")
        else()
            continue()
        endif()

        if(STAGE STREQUAL "vert")
            set(PROF "vs_6_2")
        elseif(STAGE STREQUAL "frag")
            set(PROF "ps_6_2")
        else()
            set(PROF "cs_6_2")
        endif()

        # Default FP32 permutation (or direct FP16 if stem explicitly ends with _fp16)
        set(_extra_defs "-DMNR_FP16=0")
        if(STEM MATCHES "_fp16$")
            set(_extra_defs "-enable-16bit-types;-DMNR_FP16=1")
        endif()
        mnr_compile_hlsl_unit("${DXC_BIN}" "${SC_BIN}" "${HSRC}" "${ARG_HLSL_DIR}" "${HLSL_INCLUDES}"
            "${STAGE}" "${PROF}" "${STEM}" "${ARG_OUTPUT_DIR}" "${ARG_MSL_OUTPUT_DIR}"
            "${_extra_defs}" ALL_OUTPUTS)

        # Data-driven permutations from shaders_hlsl/permutations.json
        if(_perm_count GREATER 0)
            math(EXPR _perm_last "${_perm_count} - 1")
            foreach(_pi RANGE 0 ${_perm_last})
                string(JSON _p_stem GET "${_perm_json}" "permutations" ${_pi} "stem")
                if(_p_stem STREQUAL "${STEM}")
                    list(APPEND _matched_perms "${_pi}")
                    string(JSON _p_suffix GET "${_perm_json}" "permutations" ${_pi} "suffix")
                    string(JSON _p_defs_len LENGTH "${_perm_json}" "permutations" ${_pi} "defines")
                    set(_p_defs "")
                    if(_p_defs_len GREATER 0)
                        math(EXPR _d_last "${_p_defs_len} - 1")
                        foreach(_di RANGE 0 ${_d_last})
                            string(JSON _d_val GET "${_perm_json}" "permutations" ${_pi} "defines" ${_di})
                            list(APPEND _p_defs "${_d_val}")
                        endforeach()
                    endif()
                    mnr_compile_hlsl_unit("${DXC_BIN}" "${SC_BIN}" "${HSRC}" "${ARG_HLSL_DIR}" "${HLSL_INCLUDES}"
                        "${STAGE}" "${PROF}" "${STEM}${_p_suffix}" "${ARG_OUTPUT_DIR}" "${ARG_MSL_OUTPUT_DIR}"
                        "${_p_defs}" ALL_OUTPUTS)
                endif()
            endforeach()
        endif()
    endforeach()

    # Fail closed if any entry in shaders_hlsl/permutations.json references a nonexistent HLSL stem
    if(_perm_count GREATER 0)
        math(EXPR _perm_last "${_perm_count} - 1")
        foreach(_pi RANGE 0 ${_perm_last})
            list(FIND _matched_perms "${_pi}" _was_matched)
            if(_was_matched EQUAL -1)
                string(JSON _bad_stem GET "${_perm_json}" "permutations" ${_pi} "stem")
                message(FATAL_ERROR "[MNR] shaders_hlsl/permutations.json entry #${_pi} references missing HLSL stem '${_bad_stem}'")
            endif()
        endforeach()
    endif()

    # Remove stale .spv/.metal outputs left over from deleted or renamed shaders
    file(GLOB _existing_spvs "${ARG_OUTPUT_DIR}/*.spv")
    foreach(_f ${_existing_spvs})
        list(FIND ALL_OUTPUTS "${_f}" _idx)
        if(_idx EQUAL -1)
            file(REMOVE "${_f}")
        endif()
    endforeach()
    if(ARG_MSL_OUTPUT_DIR)
        file(GLOB _existing_msls "${ARG_MSL_OUTPUT_DIR}/*.metal")
        foreach(_f ${_existing_msls})
            list(FIND ALL_OUTPUTS "${_f}" _idx)
            if(_idx EQUAL -1)
                file(REMOVE "${_f}")
            endif()
        endforeach()
    endif()

    # Build-time SPIR-V capability, spirv-val, reflection manifest & MSL ABI validation gate
    get_filename_component(_mnr_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." ABSOLUTE)
    set(_validator "${_mnr_root}/python/validate_shaders.py")
    mnr_find_python(_py_bin)
    mnr_find_spirv_val(_val_bin)
    if(ARG_REFLECTION_HEADER)
        if(NOT SC_BIN)
            message(FATAL_ERROR "[MNR] REFLECTION_HEADER requires SPIRV-Cross (.tools/spirv-cross or VULKAN_SDK) to generate ShaderReflectionTable.inc!")
        endif()
        if(NOT _py_bin OR NOT EXISTS "${_validator}")
            message(FATAL_ERROR "[MNR] REFLECTION_HEADER requires Python 3 and python/validate_shaders.py to generate ShaderReflectionTable.inc!")
        endif()
    endif()
    if(_py_bin AND EXISTS "${_validator}")
        get_filename_component(_manifest_dir "${ARG_OUTPUT_DIR}" DIRECTORY)
        set(_manifest "${_manifest_dir}/shader_reflection_manifest.json")
        set(_val_args
            "${_validator}"
            --spv-dir "${ARG_OUTPUT_DIR}"
            --src-dir "${_mnr_root}/src"
            --manifest "${_manifest}"
        )
        if(ARG_MSL_OUTPUT_DIR)
            list(APPEND _val_args --msl-dir "${ARG_MSL_OUTPUT_DIR}")
        endif()
        if(SC_BIN)
            list(APPEND _val_args --spirv-cross "${SC_BIN}")
        endif()
        if(_val_bin)
            list(APPEND _val_args --spirv-val "${_val_bin}")
        endif()
        set(_val_byproducts "")
        if(ARG_REFLECTION_HEADER)
            list(APPEND _val_args --cpp-header "${ARG_REFLECTION_HEADER}")
            set(_val_byproducts BYPRODUCTS "${ARG_REFLECTION_HEADER}")
        endif()
        file(GLOB_RECURSE _cpp_compute_sources CONFIGURE_DEPENDS
            "${_mnr_root}/src/passes/*.cpp"
            "${_mnr_root}/src/features/*.cpp"
            "${_mnr_root}/src/neural/NtcDecoder.cpp"
        )
        add_custom_command(
            OUTPUT "${_manifest}"
            ${_val_byproducts}
            COMMAND "${_py_bin}" ${_val_args}
            DEPENDS ${ALL_OUTPUTS} "${_validator}" ${_cpp_compute_sources}
            COMMENT "Validating SPIR-V capabilities, reflection ABI, compute workgroups & MSL"
            VERBATIM
        )
        list(APPEND ALL_OUTPUTS "${_manifest}")
    else()
        message(WARNING "[MNR] Python 3 not found; skipping build-time SPIR-V capability/reflection validation gate.")
    endif()

    add_custom_target(${TARGET_NAME} ALL DEPENDS ${ALL_OUTPUTS})
endfunction()
