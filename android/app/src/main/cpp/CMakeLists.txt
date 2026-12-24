cmake_minimum_required(VERSION 3.20)
project(MNRAndroidWrapper LANGUAGES C CXX)

# Delegates directly to the shared cross-platform MobileNeuralRenderer root CMakeLists.txt
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../../.." "${CMAKE_CURRENT_BINARY_DIR}/mnr_root")
