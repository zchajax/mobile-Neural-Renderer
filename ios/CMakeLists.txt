cmake_minimum_required(VERSION 3.20)
project(MNRiOSApp LANGUAGES C CXX OBJC OBJCXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 17)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_EXTENSIONS OFF)

# Usage on macOS with Xcode (100% Native Apple Metal 2.4+ RHI — ZERO MoltenVK / Vulkan SDK required!):
#   cmake -S ios -B build/ios -G Xcode \
#         -DCMAKE_SYSTEM_NAME=iOS \
#         -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0

set(MNR_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(IOS TRUE)
add_subdirectory("${MNR_ROOT}" "${CMAKE_CURRENT_BINARY_DIR}/mnr_root")

add_executable(MobileNeuralRendererIOS MACOSX_BUNDLE
    MNRAppDelegate.mm
    MNRViewController.mm
)

set_target_properties(MobileNeuralRendererIOS PROPERTIES
    MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_LIST_DIR}/Info.plist"
    XCODE_ATTRIBUTE_PRODUCT_BUNDLE_IDENTIFIER "com.mnr.ios.renderer"
    XCODE_ATTRIBUTE_TARGETED_DEVICE_FAMILY "1,2"
    XCODE_ATTRIBUTE_CLANG_ENABLE_OBJC_ARC "YES"
)

target_link_libraries(MobileNeuralRendererIOS PRIVATE
    mnr_ios
    "-framework UIKit"
    "-framework Foundation"
    "-framework QuartzCore"
    "-framework Metal"
    "-framework IOSurface"
    "-framework CoreML"
    "-framework CoreVideo"
)

option(MNR_PRECOMPILE_METALLIB "Precompile .metal shaders to binary .metallib in non-Debug iOS builds" ON)

add_custom_command(TARGET MobileNeuralRendererIOS POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:MobileNeuralRendererIOS>/shaders_msl"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${CMAKE_BINARY_DIR}/shaders_msl"
        "$<TARGET_BUNDLE_DIR:MobileNeuralRendererIOS>/shaders_msl"
    COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_BUNDLE_DIR:MobileNeuralRendererIOS>/assets"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        "${MNR_ROOT}/assets"
        "$<TARGET_BUNDLE_DIR:MobileNeuralRendererIOS>/assets"
    COMMENT "Bundling native MSL 2.4 shaders and neural assets into iOS app bundle"
)

if(MNR_PRECOMPILE_METALLIB AND APPLE)
    set(_mnr_ios_min "${CMAKE_OSX_DEPLOYMENT_TARGET}")
    if(NOT _mnr_ios_min)
        set(_mnr_ios_min "15.0")
    endif()
    add_custom_command(TARGET MobileNeuralRendererIOS POST_BUILD
        COMMAND /bin/sh "${CMAKE_CURRENT_LIST_DIR}/compile_metallib.sh"
            "$<CONFIG>"
            "$<TARGET_BUNDLE_DIR:MobileNeuralRendererIOS>/shaders_msl"
            "${_mnr_ios_min}"
        COMMENT "Precompiling .metal shaders into binary .metallib (non-Debug; Debug keeps runtime .metal)"
        VERBATIM
    )
endif()
