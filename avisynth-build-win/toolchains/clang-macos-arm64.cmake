# CMake toolchain: macOS on Apple silicon (arm64), cross-compiled on Windows; see clang-macos.cmake.
#
#   cmake -S . -B build-macos-arm64 -G Ninja ^
#         -DCMAKE_TOOLCHAIN_FILE=.../clang-macos-arm64.cmake ^
#         -DAVS_MACOS_SDK=C:/avsplus_build_deps/MacOSX27.2.sdk
set(AVS_MACOS_ARCH "arm64" CACHE STRING "Target architecture: arm64 or x86_64")
include("${CMAKE_CURRENT_LIST_DIR}/clang-macos.cmake")
